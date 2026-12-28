# Memory

`sdfg::memory` answers, for any target, which memory a part of a program reaches and how: through which pointers, at which elements, and whether two parts may touch the same ones. Transformations that move, fuse, localize or forward accesses build on it instead of walking users and subsets themselves; `tiles` and `code_motion` sit on top.

| Header | Answers | API |
|---|---|---|
| `pointer.h` | Does a subtree read or write a container through its pointer, and can the container be reached another way: does the pointer escape, is it overwritten, does a library node capture it? | `PointerUse{reads, writes, escapes, overwritten, captured}`, `uses(sdfg, node[, container])`, `body_uses(sdfg, loop, container)`, `assignments(users, container)` (moves and allocations that set the pointer itself) |
| `pointer_analyzers.h` | The policies behind `pointer.h`: callbacks on escapes, overwrites and indirect accesses, driven by a `BaseUserVisitor` | `PointerEscapeAnalyzer`, `PointerOverwriteAnalyzer`, `PointerUsedAnalyzer` |
| `layout.h` | Which elements does a memlet or a scope touch, in which layout? | `Layout`, `Access`, `AccessGroup`, `LayoutAnalysis`, `operand_layout`, `indices(user, layouts)`, `mixed_widths(analysis_manager, container)` |
| `region.h` | Do two sets of elements share one, and at which distance along a loop's counter? | `Box`, `Elements` (indices over bounded symbols), `elements(box \| layout)`, `share`, `may_overlap`, `distances`, and over lists of subsets `intersects`, `covers` |
| `reaching_definitions.h` | Which writes may each read observe, per container, over the uses the Users analysis records? | `ReachingDefinitions` |
| `pointer_definitions.h` | Which assignment (move) of a pointer does each use of it see? | `PointerDefinitions` |
| `lifetime.h` | Which node allocates or releases a buffer, on the host or a device, and when is a buffer live: does one lifetime end before another begins, does a use fall within one, is a buffer used only while it lives? | `allocated`, `released`, `Lifetime`, `lifetime`, `before`, `interferes`, `spans`, `confined` |
| `liveness.h` | Which containers may still be read, before being written whole, before and after each node? | `Liveness` (`live_before`, `live_after`), on `analysis::BackwardStructuredDataFlowAnalysis` |
| `accesses.h` | Which elements does a subtree read and write, and may two subtrees depend on one another? | `Use`, `Accesses`, `AccessAnalysis`, `may_conflict`, `reads_what_it_writes` |

The facts underneath are the IR's own: the memlet predicates (`Memlet::is_src_address_leak`, `is_dst_pointed_to_write`, ...) and each library node's `pointer_access_type`.

`AccessAnalysis` takes aliasing from the pointer facts alone: a container whose pointer escapes or is captured is read and written anywhere, one whose pointer is overwritten is written anywhere. The Users analysis only adds the reads and writes of scalars and symbols, which have no pointer.

Indices count elements of the memlet's own type. Memory the function accesses at different widths (`mixed_widths`, TypeAnalysis's `Heterogeneous` class) has indices in different units: `AccessAnalysis` takes it as accessed anywhere, detailed `ReachingDefinitions` neither separates nor covers its accesses, and loop-carried dependences on it have an unknown distance.

`AccessAnalysis` caches the accesses of each subtree it is asked for. Any change invalidates all of them, since a removed node's address may come back as a new node's; debug builds compute every cached entry again on each query and throw if it went stale.

`passes/memory/buffer_forwarding_pass.h` uses these analyses to compute intermediates directly into caller-provided result buffers.
