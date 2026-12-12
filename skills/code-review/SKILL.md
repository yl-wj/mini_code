---
name: code-review
description: Perform a structured code review covering correctness, edge cases, security, and maintainability.
---

# Code Review Skill

When asked to review code, follow this checklist before writing your final summary:

1. **Correctness & Edge Cases**: Check null/empty inputs, boundary values, off-by-one errors, and exception paths.
2. **Security**: Look for injection risks, path traversal, unsafe deserialization, and leaked secrets.
3. **Clarity & Maintainability**: Flag dead code, overly nested logic, and unclear naming.
4. **Output Format**: Group findings by severity (`Critical`, `Warning`, `Suggestion`) with file path and line numbers.
