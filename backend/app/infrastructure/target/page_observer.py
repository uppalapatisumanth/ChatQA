import json
from typing import Dict, Any, List, Optional
from playwright.sync_api import Page
from backend.app.domain.models.navigation import PageState, UIElementCandidate


class PageObserver:
    """
    PageObserver extracts compact, structured semantic and accessibility information
    from a live Playwright page without dumping raw DOM to the LLM.
    """

    EXTRACT_SCRIPT = """
    (frameInfo) => {
        function isVisible(el) {
            if (!el) return false;
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') return false;
            const rect = el.getBoundingClientRect();
            return rect.width > 0 && rect.height > 0;
        }

        function getAccessibleName(el) {
            return (
                el.getAttribute('aria-label') ||
                el.getAttribute('title') ||
                el.getAttribute('placeholder') ||
                (el.querySelector('svg title') ? el.querySelector('svg title').textContent : '') ||
                el.innerText ||
                el.value ||
                ''
            ).trim();
        }

        function isOverlayElement(el) {
            const style = window.getComputedStyle(el);
            const isFixedOrAbsolute = style.position === 'fixed' || style.position === 'absolute';
            const zIndex = parseInt(style.zIndex, 10) || 0;
            const text = (el.innerText || '').toLowerCase();
            const isCookieOrModal = (
                text.includes('cookie') ||
                text.includes('consent') ||
                text.includes('privacy notice') ||
                el.getAttribute('role') === 'dialog' ||
                el.id.includes('cookie') ||
                el.className.includes('cookie') ||
                el.className.includes('modal')
            );
            return isFixedOrAbsolute && (zIndex >= 100 || isCookieOrModal);
        }

        function collectElements(root, shadowDepth) {
            let items = [];
            try {
                const selector = 'button, a[href], input, textarea, [role="button"], [role="link"], [role="textbox"], [role="dialog"], [contenteditable="true"]';
                root.querySelectorAll(selector).forEach(el => items.push({ el: el, shadowDepth: shadowDepth }));

                root.querySelectorAll('*').forEach(node => {
                    try {
                        if (node.shadowRoot) {
                            items = items.concat(collectElements(node.shadowRoot, shadowDepth + 1));
                        }
                    } catch (e) {}
                });
            } catch (e) {}
            return items;
        }

        function collectAllMatching(root, selector) {
            let items = [];
            try {
                root.querySelectorAll(selector).forEach(el => items.push(el));
                root.querySelectorAll('*').forEach(node => {
                    try {
                        if (node.shadowRoot) {
                            items = items.concat(collectAllMatching(node.shadowRoot, selector));
                        }
                    } catch (e) {}
                });
            } catch (e) {}
            return items;
        }

        const candidates = [];
        let idCounter = frameInfo.startId || 1;
        const winW = window.innerWidth || 1;
        const winH = window.innerHeight || 1;

        let blockingOverlayFound = false;
        let blockingOverlayId = null;

        const elementEntries = collectElements(document, 0);

        elementEntries.forEach(({ el, shadowDepth }) => {
            if (!isVisible(el)) return;

            const candId = 'cand-' + (idCounter++);
            try {
                el.setAttribute('data-chatqa-id', candId);
            } catch (e) {}

            const rect = el.getBoundingClientRect();
            const tagName = el.tagName.toLowerCase();
            const role = el.getAttribute('role') || (tagName === 'a' ? 'link' : tagName);
            const text = (el.innerText || '').trim().substring(0, 100);
            const accessibleName = getAccessibleName(el).substring(0, 100);
            const inputType = el.getAttribute('type') || (tagName === 'textarea' ? 'textarea' : null);
            const placeholder = el.getAttribute('placeholder') || null;
            const currentValue = (el.value || '').trim();
            const isOverlay = isOverlayElement(el) || (el.closest && el.closest('.modal, [role="dialog"], #cookie-consent-overlay, .cookie-banner'));
            const isInNav = Boolean(el.closest && el.closest('nav, aside, [role="navigation"], [role="complementary"]'));

            if (isOverlay && !blockingOverlayFound) {
                blockingOverlayFound = true;
                blockingOverlayId = candId;
            }

            let selectorHint = `[data-chatqa-id="${candId}"]`;
            if (el.id) {
                selectorHint = `#${el.id}`;
            }

            function roundPct(val) {
                return Math.round(val * 1000) / 1000;
            }

            candidates.push({
                id: candId,
                tag_name: tagName,
                role: role,
                accessible_name: accessibleName,
                text: text,
                placeholder: placeholder,
                input_type: inputType,
                current_value: currentValue,
                is_visible: true,
                is_enabled: !el.disabled && el.getAttribute('aria-disabled') !== 'true',
                bounding_box: {
                    x: rect.x,
                    y: rect.y,
                    width: rect.width,
                    height: rect.height
                },
                viewport_relative: {
                    x_pct: roundPct(rect.x / winW),
                    y_pct: roundPct(rect.y / winH),
                    w_pct: roundPct(rect.width / winW),
                    h_pct: roundPct(rect.height / winH)
                },
                selector_hint: selectorHint,
                semantic_purpose: 'UNKNOWN',
                confidence: 0.5,
                is_in_frame: !frameInfo.isMainFrame,
                frame_url: frameInfo.frameUrl,
                frame_name: frameInfo.frameName,
                frame_depth: frameInfo.frameDepth || 0,
                is_in_shadow: shadowDepth > 0,
                shadow_depth: shadowDepth,
                is_overlay: !!isOverlay,
                is_in_nav: isInNav
            });
        });

        // Headings (supporting shadow DOM)
        const headings = [];
        collectAllMatching(document, 'h1, h2, h3').forEach((h) => {
            if (isVisible(h) && h.innerText && h.innerText.trim()) {
                headings.push(h.innerText.trim().substring(0, 80));
            }
        });

        // Dialogs (supporting shadow DOM)
        const dialogs = [];
        collectAllMatching(document, 'dialog, [role="dialog"], .modal, #cookie-consent-overlay').forEach((d) => {
            if (isVisible(d)) {
                dialogs.push((d.getAttribute('aria-label') || d.innerText || '').trim().substring(0, 80));
            }
        });

        // Iframes (supporting shadow DOM)
        const iframes = [];
        collectAllMatching(document, 'iframe').forEach((f) => {
            iframes.push(f.getAttribute('title') || f.src || f.name || 'iframe');
        });

        // Visible text snippet
        const bodyText = (document.body ? document.body.innerText || '' : '').replace(/\\s+/g, ' ').trim().substring(0, 3000);

        // Chat signals
        const chatSignals = [];
        candidates.forEach(c => {
            const lower = (c.accessible_name + ' ' + c.text).toLowerCase();
            if (lower.includes('chat') || lower.includes('help') || lower.includes('support') || lower.includes('assistant')) {
                chatSignals.push(`${c.id}: ${c.accessible_name || c.text} (${c.role})`);
            }
        });

        return {
            url: window.location.href,
            title: document.title,
            headings: headings,
            visible_text_summary: bodyText,
            interactive_elements: candidates,
            dialogs: dialogs,
            iframes: iframes,
            chat_signals: chatSignals,
            has_blocking_overlay: blockingOverlayFound,
            blocking_overlay_id: blockingOverlayId,
            viewport: { width: winW, height: winH },
            nextStartId: idCounter
        };
    }
    """

    def observe(self, page: Page) -> PageState:
        # 1. Evaluate top-level frame
        main_frame_info = {
            "isMainFrame": True,
            "frameUrl": page.url,
            "frameName": "",
            "frameDepth": 0,
            "startId": 1
        }
        main_data = page.evaluate(self.EXTRACT_SCRIPT, main_frame_info)
        
        all_candidates_raw = list(main_data.get("interactive_elements", []))
        all_headings = list(main_data.get("headings", []))
        all_dialogs = list(main_data.get("dialogs", []))
        all_iframes = list(main_data.get("iframes", []))
        all_chat_signals = list(main_data.get("chat_signals", []))
        all_summaries = [main_data.get("visible_text_summary", "")]
        next_id = main_data.get("nextStartId", len(all_candidates_raw) + 1)
        has_blocking = main_data.get("has_blocking_overlay", False)
        blocking_id = main_data.get("blocking_overlay_id")

        # 2. Recursively evaluate accessible sub-frames (iframes) across arbitrary depth
        for frame in page.frames:
            if frame == page.main_frame:
                continue
            try:
                if getattr(frame, "is_detached", lambda: False)():
                    continue

                # Calculate frame_depth from frame.parent_frame hierarchy
                depth = 0
                curr = frame
                visited = set()
                while curr and curr != page.main_frame and curr not in visited:
                    visited.add(curr)
                    depth += 1
                    try:
                        curr = getattr(curr, "parent_frame", None)
                    except Exception:
                        break

                sub_frame_info = {
                    "isMainFrame": False,
                    "frameUrl": frame.url,
                    "frameName": frame.name,
                    "frameDepth": depth,
                    "startId": next_id
                }
                sub_data = frame.evaluate(self.EXTRACT_SCRIPT, sub_frame_info)
                if sub_data:
                    sub_candidates = sub_data.get("interactive_elements", [])
                    all_candidates_raw.extend(sub_candidates)
                    all_headings.extend(sub_data.get("headings", []))
                    all_dialogs.extend(sub_data.get("dialogs", []))
                    all_chat_signals.extend(sub_data.get("chat_signals", []))
                    if sub_data.get("visible_text_summary"):
                        all_summaries.append(sub_data["visible_text_summary"])
                    next_id = sub_data.get("nextStartId", next_id + len(sub_candidates))
            except Exception:
                # Frame might be cross-origin restricted, navigating, or detached
                pass

        combined_summary = " ".join(s for s in all_summaries if s).strip()

        candidates = [
            UIElementCandidate(
                id=c["id"],
                tag_name=c["tag_name"],
                role=c.get("role"),
                accessible_name=c.get("accessible_name", ""),
                text=c.get("text", ""),
                placeholder=c.get("placeholder"),
                input_type=c.get("input_type"),
                current_value=c.get("current_value"),
                is_visible=c.get("is_visible", True),
                is_enabled=c.get("is_enabled", True),
                bounding_box=c.get("bounding_box"),
                viewport_relative=c.get("viewport_relative"),
                selector_hint=c.get("selector_hint", ""),
                semantic_purpose=c.get("semantic_purpose", "UNKNOWN"),
                confidence=c.get("confidence", 0.5),
                is_in_frame=c.get("is_in_frame", False),
                frame_url=c.get("frame_url"),
                frame_name=c.get("frame_name"),
                frame_depth=c.get("frame_depth", 0),
                is_in_shadow=c.get("is_in_shadow", False),
                shadow_depth=c.get("shadow_depth", 0),
                is_overlay=c.get("is_overlay", False),
                is_in_nav=c.get("is_in_nav", False),
            )
            for c in all_candidates_raw
        ]

        screen_type = self._infer_screen_type(
            url=main_data.get("url", ""),
            title=main_data.get("title", ""),
            headings=all_headings,
            candidates=candidates,
            chat_signals=all_chat_signals,
        )

        return PageState(
            url=main_data.get("url", page.url),
            title=main_data.get("title", ""),
            headings=all_headings,
            visible_text_summary=combined_summary,
            interactive_elements=candidates,
            dialogs=all_dialogs,
            iframes=all_iframes,
            inferred_screen_type=screen_type,
            chat_signals=all_chat_signals,
            has_blocking_overlay=has_blocking,
            blocking_overlay_id=blocking_id,
            viewport=main_data.get("viewport", {}),
        )

    def _infer_screen_type(
        self,
        url: str = "",
        title: str = "",
        headings: Optional[List[str]] = None,
        candidates: Optional[List[UIElementCandidate]] = None,
        chat_signals: Optional[List[str]] = None,
        summary: str = "",
    ) -> str:
        """
        Infers high-level screen context semantically from headings, form controls, and title.
        """
        headings = headings or []
        candidates = candidates or []
        chat_signals = chat_signals or []
        text_corpus = (
            f"{title} {url} {' '.join(headings)} {summary} {' '.join(c.accessible_name or c.text for c in candidates)}"
        ).lower()

        # Chatbot active screen: chat input and bot messages present
        has_chat_input = any(
            c.role in ["input", "textarea", "textbox"]
            and ("message" in (c.placeholder or "").lower() or "chat" in (c.accessible_name or "").lower() or "type" in (c.placeholder or "").lower())
            for c in candidates
        )
        has_chat_messages = (
            any("assistant" in s.lower() or "chat" in s.lower() for s in chat_signals)
            or any(w in text_corpus for w in ["chat-messages", "how can i assist", "virtual assistant", "support assistant", "messages"])
        )
        if has_chat_input and has_chat_messages:
            return "CHAT_OPEN"

        # Login screen: password field or username/email fields present
        has_password = any(c.input_type == "password" or "password" in (c.placeholder or "").lower() for c in candidates)
        has_login_button = any(
            any(w in (c.text or c.accessible_name).lower() for w in ["sign in", "login", "log in"])
            for c in candidates
        )
        if has_password or ("sign in" in text_corpus and has_login_button):
            return "LOGIN"

        # Support / Help area
        if any(w in text_corpus for w in ["support", "help", "contact", "assistant", "faq", "knowledge"]):
            return "SUPPORT"

        # Portal dashboard
        if any(w in text_corpus for w in ["dashboard", "schedule", "records", "overview", "portal"]):
            return "DASHBOARD"

        return "UNKNOWN"
