# SCoP — Polyhedral Representation

A *SCoP* (**Static Control Part**) is a region of a program whose control flow
and memory accesses are **affine**: loop bounds and array subscripts are linear
functions of the surrounding loop counters and a set of symbolic parameters
(problem sizes). Such regions can be described exactly by integer polyhedra,
which is what makes them amenable to precise dependence analysis, loop
transformation, and I/O modelling.

This module lifts a `StructuredSDFG` region into the polyhedral model on top of
[ISL](https://libisl.sourceforge.io/) (the Integer Set Library). The design is
derived from LLVM/Polly's `ScopBuilder` and `DependenceInfo`.

## The polyhedral model

Instead of reasoning about individual loop iterations, the polyhedral model
represents each statement with three ISL objects:

- **Iteration domain** — an `isl_set` describing *which* iterations execute. A
  loop nest `for i in [0,N): for j in [0,i)` becomes the parametric set
  `[N] -> { S[i,j] : 0 <= i < N and 0 <= j < i }`. Non-rectangular (triangular)
  loops are captured exactly.
- **Access relation** — an `isl_map` from each iteration to the array element it
  reads or writes, e.g. `{ S[i,j] -> A[i,j] }`. Reads and writes are tracked
  separately (`AccessType::READ` / `WRITE`).
- **Schedule** — an `isl_map` from iterations to logical time, encoding the
  execution order. Transformations (fusion, tiling, interchange, ...) are just
  rewrites of this schedule.

Because these are integer sets and maps, questions like *"do these two accesses
ever touch the same element?"* or *"what is the exact iteration count?"* reduce
to set intersection, projection, and counting — decided precisely by ISL rather
than by heuristics.
