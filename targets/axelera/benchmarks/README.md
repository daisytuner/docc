# Benchmarks against Axelera's AxScript ops

Times docc's modules and the Voyager SDK's hand-written AxScript ops (`model_axscript/llm/ops`) on a Metis card,
measured alike, at Qwen3-0.6B's shapes, each against float64.

```bash
cd targets/axelera/benchmarks
python run.py                      # all cases
python run.py rms_norm --json r.json
python run.py --from a.json b.json --markdown results.md   # one table of earlier runs
python micro.py                    # the cost of datapaths, instructions and copies
python calibrate.py --arch metis   # the processor model of a card, such as Metis (needs only the SDK)
```

[results.md](results.md) is the table of the latest results ([results.json](results.json)): per docc module, the I/O
lower bound at the cores' L1, the bytes the module moves there and their ratio (as the test suite records them), its
time and error, and Axelera's op for the case. Each case ran in a process of its own and each PyTorch module in one of
its own: profiling them after several other modules in one process sometimes collects no stats, which the harness
retries once.

### A whole Qwen3-0.6B decode layer

One dense decoder layer of Qwen3-0.6B (hidden 1024, 16/8 heads, MLP 3072), one token against 1024 cached tokens, on
one core, timed alike: the cycle counters of the card's profiler at 800 MHz. Axelera: the SDK's
`model_axscript.llm.evaluation.layer_benchmark --impl qwen3-metis-opt --phases decode --ctx-len 1024`, with a bundle
quantized by the SDK's own calibration (int8 weights and KV cache). docc: the Hugging Face layer through
`torch.compile`, with prepared weights and a float32 `StaticCache` that stays on the device; per call, the host sends
the new token's inputs and receives the cache's new rows.

| docc precision | docc on the card | Axelera | vs. Axelera | docc per call, host side | docc's error |
|---|---:|---:|---:|---:|---:|
| ozaki1:2 (two int8 slices) | 6.2 ms | 1.81 ms | 3.4× | 11 ms | 4–8 roundings |
| ozaki1:1 (int8, as Axelera) | 3.5 ms | 1.81 ms | 1.9× | 7.3 ms | 67–116 roundings |

Errors are in float18 roundings of the largest result, against float32 PyTorch, over 8 decode steps of the layer with random weights. One int8 slice
errs by 25–39 roundings per projection on Qwen3-0.6B's weights, two by 0.2–0.4; the weights' slicing causes most of it
(two weight slices and one activation slice still err by 13–17).

For a live demo, in two terminals:

```bash
./watch_card.sh                    # terminal 1: what the card logs (Ctrl-C to stop)
python demo.py rms_norm            # terminal 2: compile, show, run; also layer_norm, linear, --cores 2
```

`demo.py` shows the card, compiles the case with docc (the AxScript file, its programs, datapaths and MVM matmuls,
and the bytes it moves against the I/O lower bound), runs it once through docc's runtime as a NumPy call, then
100 times under the profiler, and prints its time and error next to Axelera's recorded op. Meanwhile the card logs
the first run as the program reads: the job starting, the program loaded onto AI core 0, the DMA copying `x` and `w`
into L1, the units of the one datapath (`d_ifd_0`, `d_ifd_1`, `d_dpu`, `d_odr`), the copy out, and
`Task stream executed successfully`; then each profiled run's cycles, which `watch_card.sh` also shows in µs and
which match the demo's time.

Run it in the SDK's virtual environment, from inside a git repository (the profiler records the commit), with no
other program on the card. `VOYAGER_SDK` names the SDK checkout if Python's environment is not the one in it.

## NPBench compatibility survey

The independent [npbench.py](npbench.py) runner imports the original kernels and argument-construction helpers
from `3rdParty/docc/python/benchmarks/npbench`; it does not copy or rewrite kernels. It discovers all upstream
`test_*.py` modules recursively, including those skipped for other targets.

From the repository root, in an environment with docc installed from the submodule (with the Axelera target), the Voyager SDK,
NumPy, pytest and SciPy (for SpMV):

```bash
python targets/axelera/benchmarks/npbench.py --list                 # no SDK/device access
python targets/axelera/benchmarks/npbench.py                       # complete serial smoke survey
python targets/axelera/benchmarks/npbench.py deep_learning/softmax --param N=1 --param H=1 --param SM=64
python targets/axelera/benchmarks/npbench.py polybench/gemm --size S --timeout 180
python -m pytest -q targets/axelera/benchmarks/test_npbench.py      # infrastructure tests, no card needed
```

- **Inputs.** `smoke` starts from upstream `S`, caps integer parameters at 64 and time parameters
  (`TSTEPS`, `TMAX`, `nt`, `nit`) at 2. This changes problem sizes, not kernels; it neither pads nor rounds
  dimensions to device alignment. `--size S/M/L/paper` retains the upstream parameters. `--param NAME=INTEGER`
  explicitly overrides parameters for one case. Reports record the effective parameters and input shapes/types.
  Floating inputs/scalars are converted to float32, including arrays whose initializer ignores its datatype
  argument; integer algorithms remain integer. Explicit dtypes inside kernels are unchanged.
- **Correctness.** NumPy runs on independent copies of these inputs with floating inputs promoted to float64.
  Both returns and all array arguments are checked, including mutation, shapes, return structure, integer
  results and nonfinite masks/signs. Error is measured in float18 unit roundoffs (`2^-11`) of each result's peak.
  Only exact results or results within an explicit case budget **pass**. Softmax reuses the five-rounding
  composed budget in [test_layers.py](../python/tests/models/test_layers.py). On Metis, the eight enabled
  linear-algebra kernels use input-dependent composed budgets described below; other nonexact floating results
  remain **unvalidated**, not passes. These observations are not general proofs of precision or schedule quality.
- **Isolation.** Each case runs in a fresh subprocess with its own build directory. `--timeout` (default 120s)
  covers initialization, reference, compilation and execution; a timeout kills that worker's process group,
  including compiler subprocesses. Crashes, timeouts and initialize/reference/frontend/compile/execute/verify/
  timing/metadata errors remain distinct. A killed runtime may leave the card needing operator attention;
  the survey never resets shared hardware.
- **Measurements.** After a correctness/warmup call, `--runs` (default 3) times fresh copies of the original
  inputs, so in-place kernels do not accumulate mutations across runs. Times include host call overhead,
  device runtime and transfers, **not device-only cycles**; copying test inputs is excluded.
  Compilation time and per-module planned/DDR/L1 traffic are also recorded. Instrumentation and argument
  capture are explicitly disabled because this target does not support them.
- **Reports.** `targets/axelera/benchmarks/npbench-results/results.json` and `results.md` are updated after every case.
  Per-run subdirectories retain logs, stage progress, worker results and compiler artifacts.
  Use `--output DIR` to choose another location. Survey mode reports unsupported/failing cases without failing
  the command; missing hardware/plugin and worker-protocol errors still fail it. `--strict` requires every
  selected case to pass, including numerical validation.

[The Daisy workflow](../../../.daisy/benchmarks_axelera.yml) installs matching native modules and runs this survey instead of
the old MLP demo. Its stdout contains the complete status table; JSON, Markdown and logs remain in the job's
output directory. No external artifact-upload mechanism is assumed. The `npbench` entry measures the whole
compatibility survey, not a comparable individual-kernel performance score.

### Individual Daisy benchmarks

ATAX, BiCG, GESUMMV, GEMM, K2MM, K3MM, Jacobi-2D, FDTD-2D and softmax, the kernels that compile and verify on
Metis at the upstream S size, also have separate entries with NumPy CPU baselines.
Both variants use the same S dimensions and initialized values: the NPU uses float32, and NumPy promotes
those inputs to float64, matching upstream's `precision: double` baseline tags. All variants carry framework,
device, model, precision, suite and size tags; NumPy is marked `baseline: true`.

```bash
DOCC_REUSE_BINARIES=1 python targets/axelera/benchmarks/npbench.py polybench/gemm --benchmark --size S --runs 1 --output targets/axelera/benchmarks/npbench-results/daisy/gemm
python targets/axelera/benchmarks/npbench.py polybench/gemm --benchmark --numpy --size S --runs 1
```

`--benchmark` runs exactly one case directly, rather than through the survey subprocess/reporting path.
Each measured command compiles its case itself, outside the timed calls; with `DOCC_REUSE_BINARIES=1`, as the
workflow sets, a command whose `--output` already holds the build reloads it instead.
Direct-command timeouts are enforced by Daisy; `--timeout` applies only to isolated survey workers.
Like sdfglib-auto's gym CLI, Daisy uses `mode: "manual"`, with ten measurements per entry to lower the variance;
each measurement runs the command once, which writes
the mean time of warm kernel calls over `DOCC_MEASURE_WINDOW_US` (default one second, at least three calls) to
`DAISY_CI_RUNTIME_OUTPUT` through `docc.benchmarks.perf.PerfControl`. Initialization, reference checking,
compilation, warmup, input copying and printing are outside the timed calls. Each call gets fresh inputs, including
in-place kernels. NPU timings still include host/runtime/device transfers, not just device cycles. Compilation/execution/verification failures propagate as command failures; missing accuracy
budgets remain explicitly `unvalidated` (use `--strict` to reject them). The NumPy variant needs no SDK or card.
Standalone commands print call durations; under perf's `control` mode, `PerfControl` still gates each call.

The initial Metis smoke survey covered all 41 kernels: **softmax passed**, 35 failed compilation, two failed
in the frontend, two timed out during compilation (cavity flow and covariance), and Gram-Schmidt crashed during
compilation. Main blockers include sequential/dependent loops, unsupported layouts and integer streams, including
matvec's int32 intermediates. Softmax's error was 4.195 roundings against its budget of five, but its measured L1
traffic was 40 MiB against an 8 MiB plan: numerical support alone does not establish a good schedule.

### Matvec and runtime GEMM follow-up

The focused [six-case rerun](npbench-results/mv-gemm/results.md) preserves the full initial survey separately.
Contiguous, PWORD-aligned matvec results now use the existing MVM lowering after column-to-row orientation.
Runtime GEMM coefficients stay explicit NumPy arithmetic; the target accepts float32 scalar uniforms and
read-before-overwrite array arguments. Generated names no longer let upstream's `A` argument shadow AxScript.
No AutoParallelization changes or new target passes were added.

| Case | Status | Error (roundings) | Generated L1 / planned bytes |
|---|---|---:|---:|
| ATAX | unvalidated | 4.329 | 1.47 |
| BiCG | unvalidated | 2.304 | 1.46 |
| GESUMMV | unvalidated | 2.649 | 1.23 |
| MVT | unvalidated | 2.527 | 1.48 |
| GEMM | unvalidated | 3.557 | 1.87 |
| K2MM | compile_error | - | - |

The five `unvalidated` cases compile and execute, but still need justified case-level accuracy budgets before
the survey can call them passes. K2MM hits `unordered_map::at` during scheduling. The L1 ratios are generated
traffic counters, not physical profiling or guarantees of optimal scheduling. Dedicated matvec/GEMM tests check
numerics against conditioned float64 references and retain the three-MVM and matvec traffic regressions.
The full 41-case survey has not been rerun after this batch.

### Chained matmul follow-up

[K2MM and K3MM now compile and execute](npbench-results/chained-matmul/results.md) at smoke sizes.
The scheduling failure was stale analysis after splitting fused dataflow components into new blocks;
the existing rewrite now invalidates its changed scope before querying dependencies and memory layouts.
No new transformation or AutoParallelization change was needed.

| Case | Status | Error (roundings) |
|---|---|---:|
| K2MM | unvalidated | 3.464 |
| K3MM | unvalidated | 9.395 |

These supersede the earlier K2MM scheduling error, but still need case-level accuracy budgets to pass the survey.
Dedicated regressions cover rectangular and square chains and runtime-scaled in-place accumulation,
with composed numerical bounds and exactly six/nine MVM products. Both kernels have individual Daisy entries.

### Shared-weight batch flattening

The generic compiler now folds contiguous batch and row dimensions into one matrix when the right operand is
shared and two-dimensional. It preserves buffer offsets and external shapes without adding packing or copies.
Noncontiguous inputs/outputs and genuinely batched weights retain their existing lowering.
Python retains a tensor MatMul for whole-array shared-weight batches with matching contraction dimensions,
allowing flattening before precision lowering. CPU tests cover layouts and fallback behavior; a fixed-shape
in-place reshape regression runs on Metis within the single-MatMul budget and uses exactly three MVM products.

Original NPBench DOITGEN remains **deferred**, with no individual Daisy entry or accuracy budget.
Its `NR`, `NQ`, `NP` scalar reshape parameters remain runtime values even with `symbolic_shapes=False`;
support requires separate handling of compile-time size scalars.

### GEMVER follow-up

[Original GEMVER now compiles and executes](npbench-results/gemver/results.md) at smoke size (`N=64`), including
writeback of `A`, `x` and `w`. It measures **3.799 roundings** against float64 and remains **unvalidated** pending
a justified composed accuracy budget. One measured host/runtime/transfer-inclusive call took **3.018 ms**;
this is not a device-only timing or a stable performance claim.

Vector outer products lower generically to broadcast multiplication rather than a length-one GEMM reduction.
For aligned float column broadcasts, the target's existing expansion/transpose machinery streams repeated rows
and transposes them into contiguous columns. The outer-product tests check exact float18 multiplication and
zero MVM products; GEMVER's generated module has six MVM products, three per matvec.

Read-after-write arguments retain their updated device buffers. Their buffers are conservatively initialized
with device-side copies so partial writes preserve untouched elements; read-before-overwrite-only arguments keep
the existing snapshot path without these copies. Tests cover partial writes, subsequent contractions, repeated
calls with changed inputs and one/two cores. Pointer aliases and mixed read/write pointer accesses remain unsupported.

Generated L1 traffic is **419,328 bytes** against **288,768 planned** (1.45x), including initialization-copy traffic
in the generated counters. Column materialization and conservative initialization add traffic; no optimal-schedule
claim is made. GEMVER has matching individual Daisy NPU/NumPy entries.

### Full status refresh: 2026-11-15

The [fresh 41-case smoke survey](npbench-results/status-2026-11-15/results.md) uses docc `1c57c7fe`
(`target-artifacts`), containing main `f184b08e`, and the current Axelera working tree. Both native modules were
rebuilt and installed together. This includes the merged outer-product, PyTorch scalar-op and target-default
einsum changes, plus the local row-major Ozaki, artifact, cluster-detection and batch-flattening work.

**Nine kernels execute:** softmax passes its existing budget; ATAX, BiCG, GESUMMV, MVT, GEMM, K2MM, K3MM and
GEMVER remain unvalidated without case-level budgets. Their observed errors match the earlier focused runs.
The remaining cases comprise **27 compile errors, two frontend errors, two compile timeouts and one compiler
crash**. Cavity flow and covariance exceed the 120-second compilation limit; Gram-Schmidt still terminates with
SIGSEGV during compilation. These are compiler robustness issues, not device execution failures.

The main next steps, in order:

1. **Short/unaligned matrix dimensions.** Original smoke MLP still fails on its first input, with `C_in=3`.
   An [explicit diagnostic with only `C_in=64`](npbench-results/status-2026-11-15-mlp-aligned/results.md) executes
   all three layers, bias/ReLU and softmax with `N=8` and hidden widths 64. Its initialized result matches the
   reference exactly, but this is a changed shape, not support for the original case or a general precision proof.
   Implement compiler/runtime packing and zero padding that preserve logical dimensions and external shapes,
   rather than changing the benchmark. This probe establishes that the remaining smoke MLP pipeline can run.
2. **Validated accuracy and schedule quality for the working kernels.** Derive composed numerical budgets rather
   than setting thresholds from observed errors. Generated L1/planned traffic is still 5.00x for softmax,
   1.87x for GEMM, 1.99x for K2MM and 1.93x for K3MM. Inspect materialization and fusion before claiming good
   schedules; these are generated counters, not physical measurements. Static MVM call counts must account for
   emitted per-core replicas (the current modules request four cores).
3. **The next broader compiler frontier is sequential control around parallel work.** Jacobi, heat and FDTD
   currently stop on their time loops. Supporting their control flow alone is insufficient: shifted slices and
   tails also require layout handling. Triangular/dependent algorithms, sparse gathers and mixed/aliased
   read/write accesses remain separate, larger steps.

Other unchanged blockers include Int64 streams (`compute`), noncontiguous accesses (`go_fast`, Deriche),
unaligned stencil accesses (horizontal diffusion), missing `np.cov` lowering, and correlation's symbolic output
shape mismatch. DOITGEN remains deferred; its current first diagnostic is an aliased read/write argument, and
the previously identified runtime scalar reshape dimensions still need separate handling.

Validation also passed **83 targeted CPU/compiler tests** (two expected failures) and **25 survey infrastructure
tests**. Survey timings are single host/runtime/transfer-inclusive calls, not stable performance comparisons.

### Composed linear-algebra accuracy budgets

The runner derives budgets for ATAX, BiCG, GESUMMV, MVT, GEMM, K2MM, K3MM and GEMVER from the reference inputs,
not the observed device error. They use the existing Metis `ozaki1:2` primitive model: eight float18 unit
roundoffs for a contraction (three reconstruction roundings and two 2.5-rounding scale reciprocals), as in
[test_matmul.py](../python/tests/dataflow/test_matmul.py). These are regression acceptance bounds conditional
on that tested primitive model, not universal proofs of Ozaki accuracy.

Each intermediate tracks its float64 value and an absolute error envelope. With `u = 2^-11`:

- Input conversion conservatively contributes `u * abs(input)`.
- Addition propagates both errors and adds `u * (abs(a) + abs(b) + ea + eb)`.
- Multiplication propagates `abs(a) * eb + ea * abs(b) + ea * eb`, then adds one rounding of that product.
- Matmul propagates the same three terms using matrix multiplication, then adds a uniform local allowance
  `8u * max(abs(a) @ abs(b) + propagated_error)`. A peak bound is deliberately not treated as an elementwise
  relative guarantee when feeding the next contraction.

The model follows Python's arithmetic order, including scaling before `@`, and feeds GEMVER's updated `A` and
`x` envelopes into subsequent operations. Cancellation therefore increases the allowance rather than silently
assuming nonnegative or well-conditioned results. Separate budgets cover each return/mutated argument; unchanged
arguments must remain exact. JSON reports retain the resulting per-output `budget_roundings`.

The model declines nonfinite or exceptional-range values/intermediates (outside the conservative normal-range
window `[2^-40, 2^40]`, excluding zero), unsupported architectures and a zero reference peak with nonzero error
envelope. Those cases remain unvalidated; they do not get an infinite or arbitrary tolerance. Softmax retains
its existing five-rounding budget.

For the upstream smoke initializers, the derived allowances in roundings are approximately:

| Case | Output allowances |
|---|---|
| ATAX | return: 19.77 |
| BiCG | each return: 10.01 |
| GESUMMV | return: 13.02 |
| MVT | x1: 11.01; x2: 11.00 |
| GEMM | C: 13.00 |
| K2MM | D: 24.52 |
| K3MM | return: 31.33 |
| GEMVER | A: 5.00; x: 17.93; w: 37.79 |

[All eight kernels passed a focused Metis smoke validation](npbench-results/accuracy-2026-11-15/results.md)
with these budgets, including every returned array and in-place mutation. Together with the previously validated
softmax, nine original smoke cases now have passing numerical checks. The full status-refresh report above is
the historical pre-budget snapshot; unsupported cases and schedule-quality findings are unchanged.
The infrastructure suite has 29 passing tests, covering cancellation, per-output rejection, unchanged arguments,
GEMVER's three mutations and refusal of unsupported ranges/architectures.

### MLP short-reduction follow-up

[Original MLP now compiles and executes](npbench-results/mlp/results.md) at the unchanged smoke dimensions:
`N=8`, `C_in=3`, and all three hidden/output widths 64. Before precision lowering, the target pads the first
contraction's physical reduction dimension to 64; the runtime zero-packs its two external inputs on upload.
The original kernel, public array shapes and caller arrays are unchanged.

The initialized output differs from float64 by about `9.1e-15`, but its softmax is saturated. The survey therefore
remains explicitly **unvalidated** without a case-level accuracy budget; this near-exact result is not a general
precision proof. A separate device regression runs the original kernel with signed, nonsaturated inputs and
biases, propagating absolute error through all three contractions and applying the existing softmax primitive
budget. Short reductions of both 3 and 65 also have repeated-call matmul regressions, retaining three Ozaki
MVM products and checking that input arrays and public output shapes are preserved.

Packing currently requires dense, distinct, exclusively read external float32 operands, no transposes, unit alpha,
zero beta and output columns divisible by 64. Shared/internal operands and unaligned output dimensions remain
unsupported by this preparation. This enables smoke MLP, not the upstream large presets. Schedule-quality work
and original DOITGEN remain deferred.

### Manual stencil experiments

[The hand-written stencil comparison](stencil-results/results.md) evaluates halo-tiled DPU code,
blocked convolution, an explicit dense MVM mapping and two shifted-stream attempts, before adding
compiler lowering or device time loops. All working kernels perform the same five-point update on
signed float32 data with nonzero halos, checked elementwise against float64; integer-contraction
variants include device-side two-slice conversion and reconstruction in their timings.

Tuned halo kernels take 44.4/124.0/461.9 us for 64x256/128x512/256x1024 interiors;
convolution takes 74.5/158.3/452.4 us. Both are viable candidates. Small width tiles were substantially
slower, and the tested dense matrix mapping was poor. Direct shifted loads fail SDK tensorization;
the byte-swizzle fallback encounters an SDK-generated memory-pool validation error. These are
single-core, bounded-range, single-step experiments, not general stencil support or optimality claims.

```bash
python targets/axelera/benchmarks/stencils.py --worker halo_transpose --rows 256 --columns 1024 \
  --tile-rows 128 --tile-blocks 16 --output targets/axelera/benchmarks/stencil-results/halo
python targets/axelera/benchmarks/stencils.py --worker convolution --rows 256 --columns 1024 \
  --output targets/axelera/benchmarks/stencil-results/convolution
```

The script requires the Voyager SDK checkout used by [harness.py](harness.py). The default sweep
also attempts unsupported variants, records their logs and returns nonzero for failures.

### Compiler stencil lowering

[The target stencil suite](../python/tests/dataflow/test_stencils.py) now runs aligned
single-step neighborhoods from NumPy slices. Generated kernels stage halos, transpose
source windows and evaluate the complete expression in transposed coordinates,
without changing its arithmetic order or allocating shifted DDR arrays.
Staging, transposes, packing and arithmetic are now explicit tile IR operations;
serialized schedules regenerate identical AxScript through the ordinary program
emitter.

A same-input, one-core rerun with 100 requested profiler iterations (50 samples
reported in each case) gives:

| Interior | Generated | Manual halo baseline | Generated L1 pool |
|---|---:|---:|---:|
| 64x256 | 78.6 us | 44.4 us | 527,360 B |
| 128x512 | 238.1 us | 124.1 us | 988,160 B |

Generated timings improved from 208/1262 us after eliminating tiny row-wise
neighbor copies. The explicit-IR integration preserves the previous 78.6/238.0 us
schedule within measurement noise, with identical L1 pools.
They remain about 1.8/1.9x the hand-written baseline, not schedule
parity: the generic path interleaves every neighbor and transposes multiple source
windows; the manual kernel evaluates its horizontal prefix before transposing back.
Both pass full elementwise float64 envelopes. Pools are SDK allocations, not traffic
measurements. Halo storage is explicit in the input layout, as in the manual experiment;
Aligned padded interior writeback now preserves caller-owned boundary cells.
The module first copies the caller's returned output prefix, once, costing one additional read
and write of that prefix; the dense-output timings above do not include that copy.
Compact rows realign each tile on the AI core's RISC-V, and ragged interiors clip their last tiles' copies.
Sequential (time) loops around stencils run on device by replaying one emitted body, with runtime trip counts
(see the architecture's "Sequential loops").

**NPBench `jacobi_2d` (S: N=150, TSTEPS=50) now executes as written** and matches a float18 reference that
performs the same 49 steps in the device's operation order bit for bit (both arrays). The time loop keeps both
arrays in L1 and realigns them only before and after it (see the architecture's "Stencil neighborhoods"): a call
takes about 38 ms including host transfers and the runtime worker, about 4 ms of it fixed and 0.68 ms per step
(TSTEPS 2, 50 and 200), down from about 77 ms when every step realigned each compact tile on the RISC-V
(~13 ns/element). What remains per step is the halo schedule's transposes and packing datapaths.

**NPBench `fdtd_2d` (S: 200x220, TMAX=20) executes as written** on random fields within four float18 roundings
per update and step of float64 ([test_loops.py](../python/tests/dataflow/test_loops.py)). It needs the row filled
from `_fict_[t]` (a load the time loop's counter selects; the RISC-V stores rows of 220 elements, which are not
whole PWORDs), updates in place at shifted views (fused with the frontend's copy back), and one row another step
writes next to a stencil's output. At smoke size, both time-loop kernels now **pass** budgets the harness derives by
running the kernel itself on error bounds (`EXECUTED_BUDGETS` in [npbench.py](npbench.py)): slices, sums,
differences and products of float18-rounded values, in Python's evaluation order, which the device follows.

## Method

- **Timing.** [harness.py](harness.py) compiles a module with alto and times it with the profiler of the SDK's
  `model_axscript/llm/evaluation/layer_benchmark.py`: the median device cycles of 100 runs under
  `ProfilingLevel.DEVICE_MAIN`, at Metis's 800 MHz. The time is the kernel's on the AI cores, without the host or
  the transfers to the card. docc's modules compile with docc's alto settings (no tiling injection, as docc manages
  L1), Axelera's with alto's tiling.
- **Error.** The largest error against float64, in float18 unit roundoffs (2^-11) of the largest result.
- **Cores.** Axelera's ops run on one core; their multi-core variants are separate ops. docc's programs run on one
  and two: the profiler reports nothing on four, nor for kernels too short to sample, such as one row in decode.

## What differs

- **Calibration.** Axelera's LLMs fit their lookup tables to the ranges calibration records and quantize with
  calibrated scales. The cases give them the exact ranges and scales of their operands, their best case. docc
  computes every function on all float18s and its scales on the device.
- **Weights.** Axelera's linear layers take weights quantized offline, per output channel. docc's NumPy programs take
  the float weight as an argument and quantize it on the device on every call; docc's PyTorch frontend prepares
  weights on the host instead (`docc.axelera.prepared_weights`), which these cases do not use yet.
- **Precision.** Axelera's linear layers multiply int8 once. docc's default slices each operand twice (Ozaki, three
  MVM products) for about float18; `contraction_precision="int8"` multiplies once, as Axelera does.

## Results

Metis, one card; µs per call on the AI cores; error in roundings of the largest result.

| Case | Implementation | Cores | µs | Error |
|---|---|---|---|---|
| RMSNorm, 128 × 1024 | Axelera `rms_norm_dpu_reduce` | 1 | 89.0 | 2.29 |
| | docc | 1 | 99.5 | 2.38 |
| | docc | 2 | 82.1 | 2.38 |
| LayerNorm, 128 × 1024 | Axelera `layer_norm_dpu_reduce` | 1 | 102.5 | 3.54 |
| | docc | 1 | 185.6 | 3.43 |
| | docc | 2 | 110.7 | 3.43 |
| Linear, 128 × 512 × 512 | Axelera `quantize` + `quantized_matmul_activation` | 1 | 78.5 | 26.2 |
| | docc PyTorch, weights prepared on the host, int8 (`ozaki1:1`) | 1 | 126.8 | 24.0 |
| | docc PyTorch, weights prepared on the host, int8 (`ozaki1:1`) | 2 | 110.6 | 24.0 |
| | docc PyTorch, weights prepared on the host, Ozaki (`ozaki1:2`) | 1 | 273.5 | 4.45 |
| | docc PyTorch, weights prepared on the host, Ozaki (`ozaki1:2`) | 2 | 190.5 | 4.45 |
| | docc NumPy, int8 | 1 | 599.9 | 24.5 |
| | docc NumPy, int8 | 2 | 882.2 | 24.5 |
| | docc NumPy, Ozaki (default) | 1 | 1213.3 | 3.15 |
| | docc NumPy, Ozaki (default) | 2 | 1992.9 | 3.15 |

On one core, docc's norms take 1.1 (RMSNorm) and 1.8 (LayerNorm) times as long as Axelera's at about the same error;
on two cores, docc's RMSNorm is faster than Axelera's on one.
With its weight prepared on the host, as Axelera's are quantized offline, docc's int8 linear layer takes 1.6 times
as long on one core at the same error, and 1.4 times on two; its default, Ozaki with two slices, 3.5 and 2.4 times as
long at a sixth of the error. The NumPy programs quantize the weight on the device on every call, which costs another
480 µs on one core, and more on two (OPEN_ISSUES). At 1024 × 1024, the linear
layer does not compile on one or two cores yet: docc's staged float weights overflow L1 (see OPEN_ISSUES).

## Where the time goes

Measured with the same profiler on hand-written variants of `x * 2` over 128 × 1024, staged in L1 as docc stages it:
the copies between DDR and L1 alone take 59.9 µs; a datapath per PWORD, as docc emits elementwise steps, 71.4 µs; a
datapath per row 65.6 µs; and 16 more dependent multiplications per PWORD 174.2 µs. So a dependent DPU instruction
costs about 2.65 cycles per PWORD, an extra datapath about 2 cycles, and elementwise steps are mostly copies.

docc's norms paid most for instructions per PWORD: a division by the row's norm recomputed its reciprocal, a dozen
table instructions, for every PWORD. `ReciprocalHoistingPass` computes it once per row, which halved both norms
(RMSNorm 275.0 → 136.3 µs, LayerNorm 353.5 → 206.4 µs, the same results bit for bit). What remains against
Axelera's ops: docc squares, divides and weights in separate passes over L1 where Axelera's ops keep a row in
registers in one datapath; and docc copies and computes one after the other.

The linear layer paid for the same in its quantization: each PWORD of a row recomputed the reciprocal of the row's
scale. Datapaths that walk rows now run once per row, computing what is the same for the whole row once before its
PWORDs, which took the prepared int8 layer from 202.1 to 126.8 µs and the prepared Ozaki one from 413.5 to 273.6 µs.

On two cores, the linear layer took more than five times as long as on one: each core copied its half of the
weight's columns, 512 rows of 4 PWORDs, and the DMA moves each row as a chunk of its own, about 0.97 µs each, where
the whole weight copies contiguously in 13 µs. the grids now pay for chunks (`Arch::dma_chunk_bytes`), so the
cores split the rows and each loads all of the weight: the prepared layers take 110.6 µs (int8, from 689.2) and
190.5 µs (Ozaki, from 1449.1) on two cores, faster than on one.

A row's norm, `1 / sqrt(mean + eps)`, is one DPU function, `rsqrt`, rather than a reciprocal of a square root: on
Metis two table functions became one, which took RMSNorm from 136.3 to 127.7 µs and its error from 3.31 to 2.38
roundings.

Consecutive steps over the same rows of a program now run as one datapath per row (row fusion, see the
[architecture](https://github.com/daisytuner/docc-axelera/blob/main/docs/architecture.md#row-fusion)), which hands values on in DPU registers rather than through L1.
RMSNorm runs whole as one datapath: 127.7 → 99.5 µs on one core and 100.7 → 82.1 µs on two, the same results. The
hand-written variant this follows took 101.0 µs, whether its loops over PWORDs index registers by the loop counter
or are unrolled. LayerNorm fuses its mean with the centering only (201.1 → 185.6 µs): a datapath has two feeders, and
two streams on one feeder lose the device on Metis, so its last steps, which read the centered rows, `w` and `b`,
stay apart (OPEN_ISSUES).

What remains, measured on hand-written variants of docc's own modules:

- **Row programs that read more than two values,** such as LayerNorm's `· w + b` (OPEN_ISSUES).
- **Overlapping copies with computation.** Double-buffering the input tiles of a step over 128 × 1024 (four tiles of
  32 rows) saves about 12 µs whether the step is copy-bound (74.0 → 61.9 µs, where the copies alone take 60 µs) or
  compute-bound (182.6 → 171.0 µs): the datapaths' streams and the DMA do not fully overlap. On Metis, alto requires
  the wait for an asynchronous copy before any synchronous one, in the iteration that issued it, and concurrent
  asynchronous copies on separate channels.
