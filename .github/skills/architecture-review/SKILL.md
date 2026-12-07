---
name: architecture-review
description: Analyze a proposed or existing code change from an architectural perspective, explaining what is changing, why, which components are involved, how they interact, and how the change fits the existing system architecture. Use when reviewing changes that affect system design or component structure.
---

# Architecture Review / Analysis

## Purpose

Analyze a proposed or existing code change from an architectural perspective.

The goal is to explain:

* what is changing,
* why it is changing,
* which architectural components are involved,
* how those components interact,
* and how the change fits into the existing system architecture.

This skill focuses on understanding the architecture and the design of the change. It does not perform a comprehensive cross-repository dependency or deprecation analysis; that is handled by the Dependency / Deprecation Analysis skill.

## When to use

Use this skill when:

* reviewing a pull request,
* implementing a feature,
* refactoring an existing component,
* changing service boundaries,
* introducing a new component or integration,
* changing APIs or other architectural contracts,
* or evaluating whether a proposed design fits the existing architecture.

## Analysis process

### 1. Understand the change

Identify:

* the components being added, removed, or modified,
* the current behavior,
* the proposed behavior,
* the motivation for the change,
* architectural responsibilities affected by the change.

Do not limit the analysis to files explicitly mentioned in the task. Inspect surrounding code and configuration as necessary to understand the design.

### 2. Identify architectural components

Identify relevant:

* applications,
* services,
* modules,
* libraries,
* APIs,
* databases,
* message brokers,
* events,
* external integrations,
* authentication and authorization boundaries,
* configuration,
* infrastructure components.

Explain the responsibility of each component relevant to the change.

### 3. Trace interactions

Describe how the affected components interact.

Consider:

* synchronous calls,
* asynchronous messaging,
* data flow,
* control flow,
* persistence,
* error handling,
* authentication and authorization,
* configuration,
* retries and failure handling.

Prefer a simple dependency or data-flow diagram when it improves understanding.

Example:

```
Client
  |
  | HTTP
  v
API Service
  |
  +----> Database
  |
  +----> Message Broker
              |
              v
         Worker Service
```

### 4. Analyze the proposed design

Determine:

* whether the change follows the existing architectural patterns,
* whether responsibilities remain appropriately separated,
* whether new coupling is introduced,
* whether existing abstractions are reused appropriately,
* whether a new abstraction is justified,
* whether the change introduces architectural inconsistencies.

Call out architectural risks explicitly.

### 5. Analyze boundaries

Pay particular attention to changes crossing:

* service boundaries,
* repository boundaries,
* API boundaries,
* library boundaries,
* database boundaries,
* messaging/event boundaries.

Identify what information or behavior crosses each boundary.

### 6. Identify architectural consequences

Describe consequences such as:

* increased coupling,
* reduced coupling,
* new dependencies,
* changed ownership,
* scalability implications,
* availability implications,
* consistency implications,
* security implications,
* operational complexity,
* deployment implications.

Only discuss consequences that are relevant and supported by the code or architecture.

## Output

### Applicability

Decide first whether the change is architecturally significant. It is significant when it adds, removes, or restructures components, modules, libraries, or integrations; changes dependencies or build relationships between components; changes a behavioral contract, data flow, or component responsibility (even without new imports); or introduces new workflows or infrastructure.

Bug fixes are not insignificant by default. Typo, formatting, documentation-only, and local implementation changes that do not alter component relationships, contracts, or behavior are not significant.

If the change is not significant, state exactly:

> No significant architectural changes detected.

followed by a short explanation of why the architecture analysis was skipped or why no diagram is necessary. Do not produce a diagram in that case.

If the evidence is insufficient to judge the architecture (for example, the relevant code is not in the checkout), state exactly:

> Insufficient evidence to assess architecture.

and explain what is missing. This is different from "no significant architectural changes": do not use the first statement when the analysis could not be performed.

For significant changes, produce every section below, in this order.

### Architectural Overview

Explain:

* the relevant existing architecture and the responsibilities of the affected components (base revision),
* the architectural motivation for the proposed change, only when it is supported by evidence (commit messages, PR description, or code),
* how the proposed change fits into the existing system.

Describe the proposed design even when it is problematic or the review has blocking findings.

### Architecture Diff

Produce exactly one valid Mermaid diagram in a fenced block that starts with ` ```mermaid ` and ends with a closing ` ``` ` fence. Use a Mermaid `flowchart` by default. Use `classDiagram` or `sequenceDiagram` only when inheritance, interface relationships, or interaction sequences are the primary change.

Diagram rules:

* Show the affected components and their relationships, plus a small number of unchanged neighboring components for context.
* Represent the base revision and the proposed revision in one combined diagram. Use separate "Before" and "After" diagrams only when a combined diagram would be ambiguous or unreadable.
* Mark each element with a textual status tag in its label, in addition to color: `[ADDED]`, `[REMOVED]`, `[MODIFIED]`, or `[UNCHANGED]`.
* Styling: green for added (`#dcfce7` fill, `#16a34a` stroke), red with dashed stroke for removed (`#fee2e2` fill, `#dc2626` stroke, `stroke-dasharray: 5 5`), orange for modified (`#ffedd5` fill, `#ea580c` stroke), neutral for unchanged (`#f3f4f6` fill, `#6b7280` stroke).
* Removed relationships use dotted edges (`-.->`) and are styled red with dashed stroke via `linkStyle`.
* A component is `[UNCHANGED]` unless its own code, configuration, or responsibility changed. A new relationship to an existing component does not make that component `[ADDED]`.
* Use meaningful names taken from source code or configuration (directory, package, target, class, or file names). Do not use generic names such as "Component A".
* Quote labels that contain spaces, parentheses, or other special characters, for example `A["Scheduler (base)"]`. Node identifiers must be unique and alphanumeric.
* Keep it small enough to read in a GitHub PR comment (normally at most about 15 nodes).
* Do not add implementation details, unrelated components, or a generic CI/PR pipeline diagram.
* Do not invent components, dependencies, execution paths, or runtime behavior.

Example of the required styling syntax (illustrative only; do not copy its names or relationships):

```mermaid
flowchart TD
    A["[UNCHANGED] Existing component"]
    B["[UNCHANGED] Existing dependency"]
    C["[ADDED] New component"]
    D["[REMOVED] Old adapter"]

    A --> B
    A -->|"[ADDED] new dependency"| C
    A -.->|"[REMOVED] old dependency"| D

    classDef added fill:#dcfce7,stroke:#16a34a,color:#166534
    classDef removed fill:#fee2e2,stroke:#dc2626,color:#991b1b,stroke-dasharray:5 5
    classDef unchanged fill:#f3f4f6,stroke:#6b7280,color:#374151
    class C added
    class D removed
    class A,B unchanged
    linkStyle 1 stroke:#16a34a,stroke-width:2px
    linkStyle 2 stroke:#dc2626,stroke-width:2px,stroke-dasharray:5 5
```

Remember that Mermaid `linkStyle` indexes are zero-based in declaration order of the edges.

### Change Flow

Explain the architectural flow, not a line-by-line walkthrough:

* the previous behavior (base revision),
* the proposed behavior (proposed revision),
* the important changed interactions between components,
* relevant control-flow or data-flow changes.

Use a short numbered list or a sequence diagram when it makes the flow clearer.

### Component Impact

| Component | Responsibility | Change | Architectural impact |
| --------- | -------------- | ------ | -------------------- |
| ...       | ...            | ...    | ...                  |

Classify changes at an architectural level (component, service, library, module, workflow, or contract), not per changed source file. The `Change` column uses the same tags as the diagram: `ADDED`, `REMOVED`, `MODIFIED`, or `UNCHANGED`.

### Interfaces and Boundaries

Describe affected APIs, libraries, language boundaries, repository boundaries, external integrations, authentication and authorization boundaries, and configuration contracts. For each boundary, state what information or behavior crosses it. Omit boundaries that the change does not affect.

### Architectural Risks

List significant architectural risks or inconsistencies. Separate them into:

* **Confirmed problems** — observed directly in the code or configuration.
* **Potential consequences** — plausible results that are not yet verified.
* **Unverified assumptions** — things the analysis could not confirm.

For each risk explain what it is, why it exists, and how it could be mitigated.

### Design Assessment

State whether the proposed design is:

* consistent with the existing architecture,
* acceptable with reservations,
* or architecturally problematic.

Explain the reasoning.

### Recommendations

Provide concrete recommendations where the design could be improved.

### Source Evidence

List the files, symbols, and line ranges that support each significant architectural claim. Label each reference with the revision it comes from:

* `[base]` for the base revision (the PR comparison base),
* `[proposed]` for the proposed revision.

Example: `- [proposed] src/scheduler/plan.cpp:L40-L72 — Scheduler now calls Planner directly`.

Only cite locations that were actually read. Do not fabricate file paths, symbols, or line numbers.

## Rules

* Base conclusions on actual code and configuration wherever possible.
* Do not invent architectural components or relationships.
* Distinguish observed architecture from inferred architecture.
* Keep the analysis focused on architecture rather than implementation minutiae.
* Do not perform an exhaustive search of other repositories unless required to understand an architectural boundary.
* Do not claim that a change is backward compatible or non-breaking based solely on this analysis.
  Cross-repository compatibility is handled by the Dependency / Deprecation Analysis skill.
