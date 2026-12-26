## docc::symbolic: Symbolic math engine for compiler problems

`docc/symbolic/loops/projections.h` provides `docc::symbolic::loops::interchange_dependent_domains`
for projecting a nested loop `Domain` into a `DomainSwap` without an SDFG. It does not check data
dependences; transformations must establish legality separately. Existing
symbolic expression types remain in `sdfg::symbolic`.
