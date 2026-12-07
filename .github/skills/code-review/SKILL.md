---
name: code-review
description: Review a pull request by combining an architecture review and a dependency / deprecation review. Use when reviewing pull requests, code changes, or diffs, especially changes that affect component structure, APIs, shared libraries, schemas, configuration, or deprecated functionality.
---

# Code Review

## Purpose

Review a pull request by applying two complementary analyses:

1. **Architecture Review / Analysis** — [`../architecture-review/SKILL.md`](../architecture-review/SKILL.md)
2. **Dependency / Deprecation Analysis** — [`../dependency-review/SKILL.md`](../dependency-review/SKILL.md)

Read both skill files before starting and follow their analysis processes and rules. This skill defines when each analysis applies, how the results are combined, and how findings are reported in the review.

## Review process

### 1. Understand the pull request

* Read the pull request title, description, and linked issues.
* Read the full diff.
* Inspect surrounding code and configuration as needed to understand the changed behavior.
* Identify the intent of the change and whether the diff matches that intent.

### 2. Decide which analyses apply

Run the **architecture review** when the change:

* adds, removes, or restructures components, modules, or libraries,
* changes responsibilities or boundaries between components,
* introduces new abstractions, integrations, or dependencies,
* changes control flow or data flow between components.

Run the **dependency review** when the change:

* modifies a public or internal API, function signature, or type,
* changes a shared library, schema, file format, event, or configuration,
* removes, renames, or deprecates functionality,
* changes behavior that other components or repositories may rely on.

Run both when both sets of criteria apply. If neither applies (for example, a purely local bug fix, test, or documentation change), skip both analyses and perform only the general checks in step 3.

### 3. General checks

Independently of the two analyses, check the diff for:

* correctness and logic errors,
* unhandled edge cases and error paths,
* security issues (input validation, injection, secrets, unsafe memory handling),
* concurrency and resource-lifetime issues,
* missing or inadequate tests for changed behavior,
* inconsistencies with existing conventions in the surrounding code.

### 4. Combine findings

* Deduplicate findings reported by more than one analysis.
* Attach each finding to the most specific file and line in the diff.
* Assign each finding a severity:
  * **Blocking** — incorrect behavior, confirmed breaking change without migration, security issue, or architecturally problematic design.
  * **Should fix** — significant risk, missing tests, or an architectural or compatibility concern with a clear mitigation.
  * **Suggestion** — optional improvement.
* Do not report formatting or style issues that are handled by automated tooling.

## Output

### Inline comments

For each finding, leave an inline comment on the relevant line containing:

* the severity,
* what the problem is,
* why it matters,
* a concrete fix or mitigation, with a code suggestion when practical.

### Review summary

Provide a summary comment using the following structure, in this order. Use these exact headings (level 2 for the top-level sections, level 3 for the architecture subsections):

```
## PR Overview
## Architecture Assessment
### Architectural Overview
### Architecture Diff
### Change Flow
### Component Impact
### Interfaces and Boundaries
### Architectural Risks
### Design Assessment
## Dependency Assessment
## Findings
## Reviewed Changes / Source Evidence
## Verdict
```

Rules for the summary:

* **PR Overview** — a short description of what the pull request changes and why.
* **Architecture Assessment** — the full output of the architecture review: Architectural Overview, the Architecture Diff Mermaid diagram, Change Flow, Component Impact, Interfaces and Boundaries, Architectural Risks, and Design Assessment. Never omit the overview, the diagram, or the change flow when the architecture review applies, and never drop them because the verdict is negative. Keep the Mermaid block complete and properly closed.
* If the architecture review does not apply, keep the heading and state **"No significant architectural changes detected."** with a brief explanation. Do not produce a diagram in that case.
* **Dependency Assessment** — the Cross-Repository Impact, Breaking Changes, Deprecations, Unknown / Unverified Dependencies, and migration recommendations from the dependency review, plus its Final Assessment.
* **Findings** — the table below. Do not repeat a security finding or architectural concern in several sections; mention it once in the most relevant section and reference it elsewhere.
* **Reviewed Changes / Source Evidence** — the files, symbols, and line ranges that support the significant architectural and dependency claims, labeled `[base]` or `[proposed]` as defined by the architecture-review skill.
* **Verdict** — one of the three values below.

#### Findings

| Severity | Location | Finding |
| -------- | -------- | ------- |
| ...      | ...      | ...     |

#### Verdict

One of:

* **Approve** — no blocking findings.
* **Approve with comments** — only should-fix or suggestion findings.
* **Request changes** — at least one blocking finding.

The verdict must be written as one of these exact bold values.

## Rules

* Follow the rules of both referenced skills.
* Base every finding on the actual diff, code, or configuration; do not speculate without stating the uncertainty.
* Prefer few, high-confidence findings over many low-value comments.
* Do not claim a change is non-breaking because no consumer was found.
* Do not modify code or other repositories as part of the review.
* Do not reveal or summarize your internal reasoning. Report conclusions, observable evidence, and source references only.
