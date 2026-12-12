---
name: python-testing
description: Design and verify focused Python unit tests with deterministic mocks and temporary workspaces.
---

# Python Testing Skill

When writing or updating Python tests:

1. Keep tests deterministic: mock external LLM/network calls and isolate filesystem writes inside `tempfile.TemporaryDirectory()`.
2. Cover both the happy path and key failure/guardrail paths (invalid inputs, permission denial, boundary limits).
3. Run the test suite after edits and verify exit code 0 before finishing.
