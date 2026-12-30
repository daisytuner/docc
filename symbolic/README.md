## docc::symbolic: Symbolic math engine for compiler problems

`docc/symbolic/conditions/conjunctive_normal_form.h` provides CNF conversion
and tautology checks in `docc::symbolic::conditions`. The legacy
`sdfg/symbolic/conjunctive_normal_form.h` header retains the old names.
`docc/symbolic/conditions/operations.h` provides logical and relational
operations in the same namespace; `sdfg/symbolic/symbolic.h` re-exports them.
The aliases preserve source compatibility; existing binaries must be rebuilt.

`docc/symbolic/conditions/bounds.h` extracts inclusive affine bounds and keeps
unhandled clauses as a residual condition. `docc/symbolic/loops/domain.h`
combines these bounds with a loop's initializer and stride; exact canonical bounds
and trip counts require invariant parameters and redundant residual conditions.

`docc/symbolic/expressions/operations.h` and `expressions/casts.h` provide
integer operations and fixed-width casts in `docc::symbolic::expressions`.
`expressions/runtime.h` provides dynamic allocation-size expressions in
`docc::symbolic::expressions::runtime`. The legacy `sdfg/symbolic/symbolic.h`
re-exports these names and function classes; callers must rebuild existing binaries.
`expressions/pieces.h` specializes decidable min/max operands at a given point,
reporting whether any remain unresolved.

`docc/symbolic/indexing/multi_index.h` defines `indexing::MultiIndex` for
coordinate expressions. `indexing/delinearization.h` provides delinearization
into indices and inferred inner dimensions. The legacy
`sdfg/symbolic/delinearization.h` re-exports its names; existing binaries must
be rebuilt.

`docc/symbolic/loops/projections.h` provides `docc::symbolic::loops::interchange_dependent_domains`
for projecting a nested loop `Domain` into a `DomainSwap` without an SDFG. It does not check data
dependences; transformations must establish legality separately. Basic expression
types are available in both `docc::symbolic` and `sdfg::symbolic`.

The same header provides `is_valid_strip_size` and `strip_mine_domain` for strip-mining
a single domain. Callers supply a fresh outer variable and, when available, an
exact trip count; graph-level legality and mutation remain the caller's responsibility.
`loops/pieces.h` partitions a constant positive-stride loop lattice into runs of
identically specialized expressions, subject to a caller-supplied iteration budget.
