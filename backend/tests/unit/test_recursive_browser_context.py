"""
Unit tests for Milestone 13 Phase 2:
Recursive Browser Context Handling for Nested Iframes and Open Shadow DOM.

Validates:
1. Top-level element resolution (Tiers 1-4)
2. Single-level iframe resolution
3. Nested iframe (depth 2+) resolution
4. Arbitrary-depth frame traversal
5. Open Shadow DOM element resolution
6. Iframe inside Shadow DOM resolution
7. Detached / navigating iframe graceful handling
8. Frame reload / stale element recovery
9. Unresolved target returns tier=UNRESOLVED, is_resolved=False
10. Tier 5 geometry fallback with valid coordinates
11. Tier 5 geometry fallback rejection with invalid bounding box
12. Confidence scoring strictly matches tier hierarchy
13. TargetResolutionResult backward compatibility (unpacking)
14. PageObserver extracts frame_depth and shadow_depth
15. AutonomousQAAgent executes action across nested frames
16. AutonomousQAAgent executes Tier 5 geometry click
"""
import pytest
from unittest.mock import MagicMock
from playwright.sync_api import sync_playwright

from backend.app.domain.models.agent_state import AgentAction, AgentActionType, AgentState
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    ResolutionTier,
    TargetResolutionResult,
    NavigationAction,
    NavigationActionType,
)
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def browser_context():
    """Shared headless browser instance for DOM and frame tests."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture
def page(browser_context):
    """Clean page per test."""
    pg = browser_context.new_page()
    yield pg
    pg.close()


@pytest.fixture
def adapter(page):
    """PlaywrightAdapter configured with test page."""
    ad = PlaywrightAdapter()
    ad._page = page
    return ad


# ─────────────────────────────────────────────────────────────────────────────
# 1. Top-Level Element Resolution (Tiers 1-4)
# ─────────────────────────────────────────────────────────────────────────────

def test_top_level_tier1_accessible_semantic(adapter):
    cand = UIElementCandidate(
        id="cand-1",
        tag_name="button",
        role="button",
        accessible_name="Submit Request",
        text="Submit",
        selector_hint="#btn-submit",
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-1", page_state)
    assert res.is_resolved is True
    assert res.tier == ResolutionTier.TIER_1_ACCESSIBLE_SEMANTIC
    assert res.confidence == 0.95
    assert res.locator == "role=button[name='Submit Request']"
    assert res.locator_strategy == "accessible_semantic"
    assert res.is_in_frame is False
    assert res.frame_depth == 0


def test_top_level_tier2_accessibility_attributes_placeholder(adapter):
    cand = UIElementCandidate(
        id="cand-2",
        tag_name="input",
        role=None,
        accessible_name="",
        placeholder="Type your search query",
        text="",
        selector_hint="#search-box",
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-2", page_state)
    assert res.is_resolved is True
    assert res.tier == ResolutionTier.TIER_2_ACCESSIBILITY_ATTRIBUTES
    assert res.confidence == 0.85
    assert res.locator == "[placeholder='Type your search query']"
    assert res.locator_strategy == "placeholder"


def test_top_level_tier2_accessibility_attributes_aria_label(adapter):
    cand = UIElementCandidate(
        id="cand-2b",
        tag_name="div",
        role=None,
        accessible_name="Close Modal",
        placeholder=None,
        text="",
        selector_hint=".close-btn",
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-2b", page_state)
    assert res.is_resolved is True
    assert res.tier == ResolutionTier.TIER_2_ACCESSIBILITY_ATTRIBUTES
    assert res.confidence == 0.85
    assert res.locator == "[aria-label='Close Modal']"
    assert res.locator_strategy == "aria_label"


def test_top_level_tier3_visible_text(adapter):
    cand = UIElementCandidate(
        id="cand-3",
        tag_name="span",
        role=None,
        accessible_name="",
        placeholder=None,
        text="Click here to learn more",
        selector_hint=".learn-more",
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-3", page_state)
    assert res.is_resolved is True
    assert res.tier == ResolutionTier.TIER_3_VISIBLE_TEXT
    assert res.confidence == 0.75
    assert res.locator == ":has-text('Click here to learn more')"
    assert res.locator_strategy == "visible_text"


def test_top_level_tier4_stable_attributes(adapter):
    cand = UIElementCandidate(
        id="cand-4",
        tag_name="div",
        role=None,
        accessible_name="",
        placeholder=None,
        text="",
        selector_hint="#custom-action-container",
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-4", page_state)
    assert res.is_resolved is True
    assert res.tier == ResolutionTier.TIER_4_STABLE_ATTRIBUTES
    assert res.confidence == 0.70
    assert res.locator == "#custom-action-container"
    assert res.locator_strategy == "stable_attribute"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Tier 5 Geometry Fallback & Rejections
# ─────────────────────────────────────────────────────────────────────────────

def test_tier5_geometry_fallback_valid_coordinates(adapter):
    cand = UIElementCandidate(
        id="cand-geo",
        tag_name="canvas",
        role=None,
        accessible_name="",
        placeholder=None,
        text="",
        selector_hint="",
        is_visible=True,
        bounding_box={"x": 100.0, "y": 200.0, "width": 80.0, "height": 40.0},
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-geo", page_state)
    assert res.is_resolved is True
    assert res.tier == ResolutionTier.TIER_5_GEOMETRY_FALLBACK
    assert res.confidence == 0.50
    assert res.locator is None
    assert res.locator_strategy == "geometry_fallback"
    assert res.coordinates == {"x": 140.0, "y": 220.0}


def test_tier5_geometry_fallback_rejected_when_invisible(adapter):
    cand = UIElementCandidate(
        id="cand-invis",
        tag_name="div",
        role=None,
        accessible_name="",
        placeholder=None,
        text="",
        selector_hint="",
        is_visible=False,
        bounding_box={"x": 100.0, "y": 200.0, "width": 80.0, "height": 40.0},
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-invis", page_state)
    assert res.is_resolved is False
    assert res.tier == ResolutionTier.UNRESOLVED
    assert res.confidence == 0.0
    assert res.coordinates is None


def test_tier5_geometry_fallback_rejected_invalid_dimensions(adapter):
    cand = UIElementCandidate(
        id="cand-zero-dim",
        tag_name="div",
        role=None,
        accessible_name="",
        placeholder=None,
        text="",
        selector_hint="",
        is_visible=True,
        bounding_box={"x": 100.0, "y": 200.0, "width": 0.0, "height": 40.0},
    )
    page_state = PageState(
        url="http://test.local",
        title="Test",
        interactive_elements=[cand],
    )

    res = adapter.resolve_target("cand-zero-dim", page_state)
    assert res.is_resolved is False
    assert res.tier == ResolutionTier.UNRESOLVED
    assert res.confidence == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 3. Unresolved Target & Hierarchy Scoring
# ─────────────────────────────────────────────────────────────────────────────

def test_unresolved_target_returns_unresolved(adapter):
    res_none = adapter.resolve_target(None)
    assert res_none.is_resolved is False
    assert res_none.tier == ResolutionTier.UNRESOLVED
    assert res_none.confidence == 0.0
    assert res_none.locator is None

    res_empty = adapter.resolve_target("   ")
    assert res_empty.is_resolved is False
    assert res_empty.tier == ResolutionTier.UNRESOLVED

    res_missing = adapter.resolve_target("non_existent_element_xyz")
    assert res_missing.is_resolved is False
    assert res_missing.tier == ResolutionTier.UNRESOLVED


def test_confidence_scoring_strictly_matches_hierarchy():
    tier1_cand = UIElementCandidate(id="1", tag_name="btn", role="button", accessible_name="A")
    tier2_cand = UIElementCandidate(id="2", tag_name="input", placeholder="B")
    tier3_cand = UIElementCandidate(id="3", tag_name="p", text="C")
    tier4_cand = UIElementCandidate(id="4", tag_name="div", selector_hint="#d")
    tier5_cand = UIElementCandidate(id="5", tag_name="div", is_visible=True, bounding_box={"x": 0, "y": 0, "width": 10, "height": 10})

    mock_ad = PlaywrightAdapter()
    ps = PageState(url="", title="", interactive_elements=[tier1_cand, tier2_cand, tier3_cand, tier4_cand, tier5_cand])

    r1 = mock_ad.resolve_target("1", ps)
    r2 = mock_ad.resolve_target("2", ps)
    r3 = mock_ad.resolve_target("3", ps)
    r4 = mock_ad.resolve_target("4", ps)
    r5 = mock_ad.resolve_target("5", ps)
    r0 = mock_ad.resolve_target("999", ps)

    assert r1.confidence > r2.confidence > r3.confidence > r4.confidence > r5.confidence > r0.confidence
    assert (r1.confidence, r2.confidence, r3.confidence, r4.confidence, r5.confidence, r0.confidence) == (0.95, 0.85, 0.75, 0.70, 0.50, 0.0)


def test_target_resolution_result_backward_compatibility():
    """Verifies that unpacking `target, context = result` works transparently."""
    dummy_ctx = MagicMock()
    res = TargetResolutionResult(
        context=dummy_ctx,
        locator="#submit",
        locator_strategy="stable_attribute",
        tier=ResolutionTier.TIER_4_STABLE_ATTRIBUTES,
        confidence=0.70,
        is_resolved=True,
    )
    locator, context = res
    assert locator == "#submit"
    assert context == dummy_ctx


# ─────────────────────────────────────────────────────────────────────────────
# 4. Multi-Frame Resolution (Single-Level, Nested, Arbitrary Depth)
# ─────────────────────────────────────────────────────────────────────────────

def test_single_level_iframe_resolution(page, adapter):
    page.set_content("""
        <html>
            <body>
                <h1>Top Page</h1>
                <iframe id="child-frame" name="child_frame" srcdoc="<button id='frame-btn' aria-label='Frame Button'>Click Child</button>"></iframe>
            </body>
        </html>
    """)
    page.wait_for_timeout(300)

    child_frame = None
    for f in page.frames:
        if f != page.main_frame:
            child_frame = f
            break
    assert child_frame is not None

    cand = UIElementCandidate(
        id="cand-f1",
        tag_name="button",
        role="button",
        accessible_name="Frame Button",
        is_in_frame=True,
        frame_name="child_frame",
        frame_depth=1,
    )
    page_state = PageState(url=page.url, title="Test", interactive_elements=[cand])

    res = adapter.resolve_target("cand-f1", page_state)
    assert res.is_resolved is True
    assert res.is_in_frame is True
    assert res.frame_depth == 1
    assert res.context == child_frame
    assert res.locator == "role=button[name='Frame Button']"


def test_nested_iframe_depth_2_plus_resolution(page, adapter):
    """Page -> Iframe Level 1 -> Iframe Level 2."""
    page.set_content("""
        <html>
            <body>
                <iframe id="frame1" name="frame1" srcdoc="
                    <iframe id='frame2' name='frame2' srcdoc='<button id=\\'deep-btn\\' aria-label=\\'Deep Button\\'>Deep</button>'></iframe>
                "></iframe>
            </body>
        </html>
    """)
    page.wait_for_timeout(500)

    frame2 = None
    for f in page.frames:
        if f.name == "frame2":
            frame2 = f
            break
    assert frame2 is not None
    assert adapter._get_frame_depth(frame2) == 2

    cand = UIElementCandidate(
        id="cand-deep",
        tag_name="button",
        role="button",
        accessible_name="Deep Button",
        is_in_frame=True,
        frame_name="frame2",
        frame_depth=2,
    )
    page_state = PageState(url=page.url, title="Nested", interactive_elements=[cand])

    res = adapter.resolve_target("cand-deep", page_state)
    assert res.is_resolved is True
    assert res.is_in_frame is True
    assert res.frame_depth == 2
    assert res.context == frame2
    assert res.locator == "role=button[name='Deep Button']"


def test_arbitrary_depth_frame_traversal(adapter):
    """Simulates depth 4 frame hierarchy via mock frame parentage."""
    main_frame = MagicMock()
    main_frame.parent_frame = None

    f1 = MagicMock()
    f1.parent_frame = main_frame
    f1.is_detached = MagicMock(return_value=False)
    f1.name = "f1"
    f1.url = "http://f1"

    f2 = MagicMock()
    f2.parent_frame = f1
    f2.is_detached = MagicMock(return_value=False)
    f2.name = "f2"
    f2.url = "http://f2"

    f3 = MagicMock()
    f3.parent_frame = f2
    f3.is_detached = MagicMock(return_value=False)
    f3.name = "f3"
    f3.url = "http://f3"

    f4 = MagicMock()
    f4.parent_frame = f3
    f4.is_detached = MagicMock(return_value=False)
    f4.name = "f4"
    f4.url = "http://f4"

    mock_page = MagicMock()
    mock_page.main_frame = main_frame
    mock_page.frames = [main_frame, f1, f2, f3, f4]

    mock_adapter = PlaywrightAdapter()
    mock_adapter._page = mock_page

    assert mock_adapter._get_frame_depth(main_frame) == 0
    assert mock_adapter._get_frame_depth(f1) == 1
    assert mock_adapter._get_frame_depth(f2) == 2
    assert mock_adapter._get_frame_depth(f3) == 3
    assert mock_adapter._get_frame_depth(f4) == 4

    cand = UIElementCandidate(
        id="cand-f4",
        tag_name="button",
        role="button",
        accessible_name="Level 4 Button",
        is_in_frame=True,
        frame_name="f4",
        frame_depth=4,
    )
    ps = PageState(url="", title="", interactive_elements=[cand])
    res = mock_adapter.resolve_target("cand-f4", ps)

    assert res.is_resolved is True
    assert res.frame_depth == 4
    assert res.context == f4


# ─────────────────────────────────────────────────────────────────────────────
# 5. Open Shadow DOM Resolution & Extraction
# ─────────────────────────────────────────────────────────────────────────────

def test_open_shadow_dom_element_resolution(page, adapter):
    page.set_content("""
        <html>
            <body>
                <div id="host"></div>
                <script>
                    const host = document.getElementById('host');
                    const shadow = host.attachShadow({ mode: 'open' });
                    shadow.innerHTML = '<button id="shadow-click" aria-label="Shadow Action">Shadow Click</button>';
                </script>
            </body>
        </html>
    """)
    page.wait_for_timeout(200)

    observer = PageObserver()
    state = observer.observe(page)

    shadow_cands = [c for c in state.interactive_elements if c.is_in_shadow]
    assert len(shadow_cands) >= 1
    cand = shadow_cands[0]
    assert cand.is_in_shadow is True
    assert cand.shadow_depth == 1
    assert cand.accessible_name == "Shadow Action"

    res = adapter.resolve_target(cand.id, state)
    assert res.is_resolved is True
    assert res.is_in_shadow is True
    assert res.shadow_depth == 1
    assert res.tier == ResolutionTier.TIER_1_ACCESSIBLE_SEMANTIC


def test_iframe_inside_shadow_dom_resolution(page, adapter):
    page.set_content("""
        <html>
            <body>
                <div id="shadow-host"></div>
                <script>
                    const host = document.getElementById('shadow-host');
                    const shadow = host.attachShadow({ mode: 'open' });
                    shadow.innerHTML = '<iframe id="shadow-frame" name="shadow_iframe" srcdoc="<button id=\\'btn-in-iframe\\' aria-label=\\'Iframe In Shadow\\'>Inside</button>"></iframe>';
                </script>
            </body>
        </html>
    """)
    page.wait_for_timeout(500)

    observer = PageObserver()
    state = observer.observe(page)

    iframe_cands = [c for c in state.interactive_elements if c.is_in_frame]
    assert len(iframe_cands) >= 1
    target_cand = iframe_cands[0]
    assert target_cand.accessible_name == "Iframe In Shadow"
    assert target_cand.frame_depth == 1

    res = adapter.resolve_target(target_cand.id, state)
    assert res.is_resolved is True
    assert res.is_in_frame is True
    assert res.frame_depth == 1


# ─────────────────────────────────────────────────────────────────────────────
# 6. Detached & Reloaded Frame Resilience
# ─────────────────────────────────────────────────────────────────────────────

def test_detached_navigating_iframe_graceful_handling():
    """A frame that reports is_detached=True should be safely skipped."""
    detached_frame = MagicMock()
    detached_frame.is_detached = MagicMock(return_value=True)
    detached_frame.name = "detached_frame"

    main_frame = MagicMock()
    main_frame.parent_frame = None

    mock_page = MagicMock()
    mock_page.main_frame = main_frame
    mock_page.frames = [main_frame, detached_frame]

    adapter = PlaywrightAdapter()
    adapter._page = mock_page

    cand = UIElementCandidate(
        id="cand-det",
        tag_name="button",
        role="button",
        accessible_name="Btn",
        is_in_frame=True,
        frame_name="detached_frame",
    )
    ps = PageState(url="", title="", interactive_elements=[cand])

    # Should not throw exception and should fall back gracefully to main page
    res = adapter.resolve_target("cand-det", ps)
    assert res.is_resolved is True
    assert res.context == mock_page


def test_frame_reload_stale_element_recovery(page, adapter):
    """Simulates frame navigation/reload and ensures resolve_target binds to the fresh frame."""
    page.set_content("""
        <html>
            <body>
                <iframe id="test-frame" name="dyn_frame" srcdoc="<button id='v1' aria-label='Version 1'>V1</button>"></iframe>
            </body>
        </html>
    """)
    page.wait_for_timeout(300)

    cand_v1 = UIElementCandidate(
        id="cand-v1",
        tag_name="button",
        role="button",
        accessible_name="Version 1",
        is_in_frame=True,
        frame_name="dyn_frame",
        frame_depth=1,
    )
    ps_v1 = PageState(url=page.url, title="", interactive_elements=[cand_v1])
    res_v1 = adapter.resolve_target("cand-v1", ps_v1)
    assert res_v1.is_resolved is True

    # Reload the frame with new content
    page.evaluate("""
        const fr = document.getElementById('test-frame');
        fr.srcdoc = "<button id='v2' aria-label='Version 2'>V2</button>";
    """)
    page.wait_for_timeout(400)

    cand_v2 = UIElementCandidate(
        id="cand-v2",
        tag_name="button",
        role="button",
        accessible_name="Version 2",
        is_in_frame=True,
        frame_name="dyn_frame",
        frame_depth=1,
    )
    ps_v2 = PageState(url=page.url, title="", interactive_elements=[cand_v2])
    res_v2 = adapter.resolve_target("cand-v2", ps_v2)
    assert res_v2.is_resolved is True
    assert res_v2.locator == "role=button[name='Version 2']"


# ─────────────────────────────────────────────────────────────────────────────
# 7. PageObserver Frame & Shadow Depth Extraction
# ─────────────────────────────────────────────────────────────────────────────

def test_page_observer_extracts_frame_depth_and_shadow_depth(page):
    page.set_content("""
        <html>
            <body>
                <div id="sh-host"></div>
                <script>
                    const host = document.getElementById('sh-host');
                    const shadow = host.attachShadow({ mode: 'open' });
                    shadow.innerHTML = `
                        <button id="btn-s1" aria-label="S1">S1</button>
                        <div id="nested-host"></div>
                    `;
                    const nh = shadow.getElementById('nested-host');
                    const ns = nh.attachShadow({ mode: 'open' });
                    ns.innerHTML = '<input id="nested-input" placeholder="Deep Shadow" />';
                </script>
            </body>
        </html>
    """)
    page.wait_for_timeout(300)

    observer = PageObserver()
    state = observer.observe(page)

    btn_s1 = next((c for c in state.interactive_elements if c.accessible_name == "S1"), None)
    assert btn_s1 is not None
    assert btn_s1.is_in_shadow is True
    assert btn_s1.shadow_depth == 1
    assert btn_s1.frame_depth == 0

    inp_s2 = next((c for c in state.interactive_elements if c.placeholder == "Deep Shadow"), None)
    assert inp_s2 is not None
    assert inp_s2.is_in_shadow is True
    assert inp_s2.shadow_depth == 2
    assert inp_s2.frame_depth == 0


# ─────────────────────────────────────────────────────────────────────────────
# 8. AutonomousQAAgent Action Execution Across Frames & Geometry Click
# ─────────────────────────────────────────────────────────────────────────────

def test_autonomous_qa_agent_executes_action_across_nested_frames(page):
    page.set_content("""
        <html>
            <body>
                <iframe id="fr" name="chat_frame" srcdoc="<button id='action-btn' onclick='window.__clicked=true' aria-label='Action Button'>Click Me</button>"></iframe>
            </body>
        </html>
    """)
    page.wait_for_timeout(300)

    adapter = PlaywrightAdapter()
    adapter._page = page

    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=adapter,
        page_observer=PageObserver(),
    )

    cand = UIElementCandidate(
        id="cand-action",
        tag_name="button",
        role="button",
        accessible_name="Action Button",
        is_in_frame=True,
        frame_name="chat_frame",
        frame_depth=1,
    )
    page_state = PageState(url=page.url, title="", interactive_elements=[cand])
    agent_state = AgentState(
        execution_id="exec-test-1",
        task_objective="Test click",
        start_url=page.url,
        current_url=page.url,
        max_steps=5,
    )

    action = AgentAction(
        action_type=AgentActionType.BROWSER_CLICK,
        target_hint="cand-action",
    )

    success, err, resp, wait_ms = agent._execute_action(action, page_state, agent_state)
    assert success is True, f"Action execution failed: {err}"
    assert err is None


def test_autonomous_qa_agent_executes_tier5_geometry_click(page):
    page.set_content("""
        <html>
            <body>
                <button id="geo-btn" style="position:absolute; left:50px; top:50px; width:100px; height:40px;" onclick="window.__clicked=true">Geo Click</button>
            </body>
        </html>
    """)
    page.wait_for_timeout(200)

    adapter = PlaywrightAdapter()
    adapter._page = page

    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=adapter,
        page_observer=PageObserver(),
    )

    # Candidate has no accessible name or selector hint, only visible bounding box
    cand = UIElementCandidate(
        id="cand-pure-geo",
        tag_name="button",
        role=None,
        accessible_name="",
        placeholder=None,
        text="",
        selector_hint="",
        is_visible=True,
        bounding_box={"x": 50.0, "y": 50.0, "width": 100.0, "height": 40.0},
    )
    page_state = PageState(url=page.url, title="", interactive_elements=[cand])
    agent_state = AgentState(
        execution_id="exec-test-2",
        task_objective="Test geometry click",
        start_url=page.url,
        current_url=page.url,
        max_steps=5,
    )

    action = AgentAction(
        action_type=AgentActionType.BROWSER_CLICK,
        target_hint="cand-pure-geo",
    )

    success, err, resp, wait_ms = agent._execute_action(action, page_state, agent_state)
    assert success is True
    assert err is None

    # Verify DOM was clicked via mouse
    was_clicked = page.evaluate("() => window.__clicked === true")
    assert was_clicked is True
