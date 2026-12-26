## docc::symbolic: Symbolic math engine for compiler problems

`docc/symbolic/loops/projections.h` provides `docc::symbolic::loops::interchange_dependent_domains`
for projecting a nested loop `Domain` into a `DomainSwap` without an SDFG. It does not check data
dependences; transformations must establish legality separately. Existing
symbolic expression types remain in `sdfg::symbolic`.

The same header provides `is_valid_strip_size` and `strip_mine_domain` for strip-mining
a single domain. Callers supply a fresh outer variable and, when available, an
exact trip count; graph-level legality and mutation remain the caller's responsibility.
