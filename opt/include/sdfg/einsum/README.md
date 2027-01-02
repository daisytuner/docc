# Einsum

*Einsum* (short for **Einstein summation**) is a compact notation for describing
operations on tensors (multi-dimensional arrays). Instead of writing explicit
loops, you label each dimension of every operand with an index and let the
notation describe how those indices relate.

A matrix multiplication `C = A · B` is written as:

```
C[i,j] = A[i,k] * B[k,j]   summed over k
```

Read this as: *for every output element `C[i,j]`, multiply the matching
elements of `A` and `B` and sum the products over the shared index `k`.*

The core rules are:

- **Indices that appear in the output** (`i`, `j`) select *where* results are
  written. Each combination produces one output element.
- **Indices that appear only on the inputs** (`k`) are **summation indices**:
  the computation reduces (sums) over every value they take.
- **Repeated input indices** describe how operands are contracted together.

With this handful of rules a single expression can express matrix
multiplication, dot products, outer products, transposition, trace, batched
contractions, and more.

## Einsum Detection: Lifting loops into tensor operations

Numerical code usually expresses tensor math as explicit, hand-written loop
nests:

```c
for (i = 0; i < N; i++)
  for (j = 0; j < M; j++)
    for (k = 0; k < K; k++)
      C[i][j] += A[i][k] * B[k][j];
```

At the loop level, a compiler only sees scalar loads, a multiply, an add, and
stores. The fact that this *is* a matrix multiplication — and that a highly
tuned `gemm` kernel exists for it — is lost.

The purpose of this module is to **raise the level of abstraction**: detect the
tensor-algebra pattern buried in the loops and replace it with a tensor library
node. Once the computation is a tensor node, the compiler can:

- **Map it to optimized libraries** (BLAS `dot`, `gemm`, ...) or accelerator
  units, as each target sees fit.
- **Reason about it as one operation** instead of many scalar statements
  (e.g. estimate FLOPs, change its precision).
- **Leave it as loops** when it matches no tensor node, so nothing is lost by
  trying.

## Pipeline

1. **Detection** (`EinsumDetection`, `einsum_detection.h`) walks the SDFG
   without changing it. It lifts reductions (`y += ...`, `y -= ...`, fused
   multiply-adds) and existing `EinsumNode`s into `EinsumCluster`s, folds the
   multiplications feeding them in, and grows each cluster by the loops around
   it while they contain nothing else. `EinsumCluster::linear_access` gives
   each operand's element as a linear function of the cluster's dims.
2. **Replacement** (`EinsumReplacer`, `einsum_replacer.h`) turns a cluster into
   something else through `replace_einsum_cluster`, which removes the original
   loops or nodes afterwards. `Einsum2MatMul` (`replacers/`) maps any
   contraction of two operands to a `MatMulNode`: each dim is batch, M, N or K
   by the operands it indexes, a missing M or N becomes extent 1 (matrix-vector
   and dot products), scalar factors such as alpha are applied by a map after
   the MatMul, and a fill zeroing the result before the loops is folded in.
   `Einsum2Sum` maps a sum over one operand (row sums, totals) to a `SumNode`,
   and `Einsum2Elementwise` a product summing nothing (outer and Hadamard
   products) to an elementwise `TaskletTensorNode`. `EinsumResult` decides
   whether the node writes the result itself or a buffer that is scaled and
   added into it. Replacers for targets, as `GpuMmaEinsumReplacer`, refine
   `Einsum2MatMul`.
3. **Frontends** call `lift_contractions` (`passes/einsum_passes.h`), which
   distributes loops, so that zero fills leave the nests of contractions, and
   runs `EinsumClusterDetectionPass` with `Einsum2Tensor`, trying the MatMul,
   the sum and the elementwise product in turn: every cluster one of them
   takes is replaced, every other one stays as it is.
4. **Targets** lower the tensor nodes: on CPUs `MatMulBlasExpander` calls GEMM,
   with a unit dim for matrix-vector products, or DOT; GPUs call cuBLAS and
   rocBLAS or tile MMA units; what no target takes expands into loops again.

`EinsumNode` remains for einsums the frontends build directly (NumPy's
`einsum`); detection reads them like loops, and `EinsumExpansionPass` expands
those no replacer took.
