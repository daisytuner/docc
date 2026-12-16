---
name: debug-output-review
description: Flag direct console output in newly added or modified C++ and Python code during PR review, while allowing project C++ debug and warning helpers and standard Python warnings.
---

# Debug Output Review

Review added or modified lines in the PR diff. Flag direct console output
regardless of whether the message looks like debugging or a warning.

## C++

- Flag direct writes to `std::cout` or `std::cerr`, including writes through a
  `using` declaration or alias when the diff makes the target clear.
- Allow calls to `DEBUG_PRINT`, `DEBUG_PRINTLN`, and `WARN_PRINTLN`.
  Do not flag the `std::cerr` writes inside those helper definitions.
- Suggest removing stray output, using `DEBUG_PRINT` or `DEBUG_PRINTLN` for
  debug diagnostics, or using `WARN_PRINTLN` for a genuine warning.

## Python

- Flag calls to the built-in `print()`, including `builtins.print()`.
  Printing to `sys.stderr` or prefixing a message with `WARNING` is not an
  exception.
- Allow `warnings.warn()` and calls imported from the standard-library
  `warnings` module when the import is clear.
- Suggest removing stray output or using `warnings.warn()` if the message
  reports a genuine warning.

## Findings

Report the exact changed line and explicitly recommend removing the print if
it is unnecessary. If the output is useful, name the appropriate replacement
from the rules above instead of recommending a replacement unconditionally.
For example: "Remove these prints if they are no longer needed, or use
`DEBUG_PRINTLN` if the diagnostic is still useful."

Do not flag examples in comments or strings, unchanged code, or calls whose
target cannot be established from the available evidence.
