# Code Motion: Running a Subtree at Another Point

Code motion changes *where* a subtree of the structured control flow runs, not what it computes:
a child moves to another position in its sequence, or out of a loop to run once instead of in every iteration.
Unlike the loop reorderings in `reordering/`, the subtree's instances stay the same up to repetition; only their position relative to their neighbours changes.

## Transformations

| Transformation | Moves | Legal if |
|---|---|---|
| `MoveChild(child, position)` | a child of a sequence to `position` in it | the child and the siblings it passes are movable, and the child depends on none of them |
| `BlockFission(block)` | each weakly connected component of a block's dataflow into a block of its own, in topological order; constants shared between components are copied | the block is movable and no component writes a container another uses, as data or as a symbol |
| `HoistChild(loop, child, after)` | a child of a loop's body before (or after) the loop | the loop runs at least once, the child has no side-effecting library nodes, does not use the counter or read what it writes, and does not write loop-header symbols; the loop uses no locally aliased pointer, and no other child writes what the child accesses in any pair of iterations; only children after it in the body may read what it writes, and only when moving before the loop |
| `HoistAllocation(for, allocation, release)` | a sequential loop's transient malloc and free around the loop | the loop runs at least once, the body has no escaping control flow or unmodeled side effects, the size is invariant and not locally aliased, and the pointer is confined to the allocation's lifetime and inaccessible outside the loop |

## Passes

`LoopInvariantCodeMotion` discovers invariant blocks in `For` and `Map` loops and applies `HoistChild`. It also reuses
eligible transient malloc buffers across iterations of sequential `For` loops through `HoistAllocation`.
This assumes allocation failure and allocator side effects are unobservable for those transient buffers;
the buffer's contents are uninitialized at the start of each original iteration.
`HoistChild` conservatively keeps side-effecting library nodes and loops containing locally aliased pointers in place,
and does not move writes to loop-header symbols. `CommonBranchCodeMotion` factors identical boundary blocks of complete
branches, without moving writes to branch-condition symbols or their local aliases before the conditions. It recognizes
assignment blocks, single-tasklet blocks, pointer moves, and selected standard-library operations.
The frontend code-motion pipeline, `sdfg::code_motion::pipeline()` in `code_motion.h`, runs both passes to a fixed point.

The dependence analysis compares accesses by container name. It does not relate different names for
locally aliased storage, and distinct pointer arguments may alias at runtime. `HoistChild` conservatively
rejects loops that use locally aliased or overwritten pointers, but `MoveChild` and other clients of
`memory::may_conflict` still require inter-container alias analysis.

A subtree is *movable* if it transfers no control (return, or break and continue outside a while loop within) and calls no library node with side effects other than its accesses: a library node with side effects may move if it has memlets and describes every pointer it takes (`LibraryNode::pointer_use_creates_side_effects`), as allocations, frees and tile copies do; one without memlets, as a barrier, stays. A pointer a library node invalidates, as a free does, counts as written all over.

## Dependences Between Subtrees

`memory::may_conflict(first, second, scope, kinds)` ([sdfg/memory](../../../../sdfg/include/sdfg/memory/README.md)) decides whether two subtrees depend on one another by flow (the first writes what the second reads), anti (the first reads what the second writes) or output (both write) dependences.
For each container the kinds relate, the elements both access must be disjoint:

- The elements are the boxes `memory::LayoutAnalysis` bounds them by: per memlet in a block, per access group in any other subtree. `memory::AccessAnalysis` caches them per subtree.
- A container is accessed anywhere if a subtree uses it as a symbol (in a subset, condition, loop header or assignment), views, moves or captures its pointer, or touches it through a memlet no tile covers.
- Whether a subtree reads or writes a container follows the users and the library nodes' pointer metadata.
- The tiles are compared with ISL. Symbols constant in `scope` take the same value in both subtrees, so `B[0:N]` and `B[N:2N]` are disjoint; the others take any value in each, so marking a loop's counter non-constant compares the subtrees across all pairs of iterations.
