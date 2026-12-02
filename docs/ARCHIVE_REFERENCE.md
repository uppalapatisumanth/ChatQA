# ChatQA Pro: Clean Slate & Archive Reference

- **Reset Date**: 2026-09-04
- **Repository Path**: `d:\chatQa`
- **Initial Status**: Workspace initialized as a clean, empty repository.
- **Legacy Systems**: VoiceQA Pro and legacy experimental ChatQA prototypes are paused and archived externally.
- **Architectural Policy**:
  - No legacy code carried forward.
  - No company-specific data, credentials, or proprietary rules.
  - Core engine is domain-agnostic; all domain rules originate from customer requirement/knowledge inputs.
  - Multi-provider AI core with local Ollama (`qwen3:4b`, `qwen2.5-coder:7b`) and interchangeable adapters for future providers (Gemini, Grok, NVIDIA).
  - Playwright acts strictly as "Hands" (DOM interaction), with AI as "Brain" (decision making).
