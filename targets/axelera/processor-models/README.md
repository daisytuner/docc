# Processor models

The processor models of the Axelera target, one per generation of AI processors, in the v2 machine-model format: each file
describes the processor for the `axelera` target, its `topology` (cores, memories, MVM) and its `calibration` (peaks,
bandwidths, overheads), under the name a runner's accelerator matches (`axelera_metis`). The target and its scheduler
read only the topology, as docc's `scheduling::machine_model::MachineModel`; the calibration is for performance
models.

| File | Generation | Status |
|---|---|---|
| [axelera-metis.json](axelera-metis.json) | Metis | Measured on a Metis card |

CMake compiles the model of every generation listed in `AXELERA_GENERATIONS` ([CMakeLists.txt](../CMakeLists.txt))
into the target (`Arch::processor()` in
[machine.h](../include/docc/target/axelera/machine.h)), which plans with their sizes: the cores (`device`), the
64 lanes of a PWORD (`simd`, `aligned`: datapaths stream whole PWORDs only, so a read at another lane offset reads
a realigned copy), the L1 each core owns and the L2 the cores share, less what alto reserves (a memory's
`size_bytes` is what software may use of it). Each core's
MVM (`contraction_units`, einsum `mk,kn->mn`) multiplies int8 rows streamed from L1 with a panel of weights resident
in its IMC, a tier dedicated to it (256 blocks of 64 × 64 on Metis), in whole PWORDs of the reduction
and of the columns, summing in int32.

## Units

As in sdfglib-auto's `tuning/machine-models`: `peak_flop` in FLOP/µs (GFLOP/s × 1000), `bandwidth` in bytes/µs (GB/s
× 1000), `launch_overhead` in µs. A multiply-accumulate counts 2 FLOP, as an FMA does in the GPU models; Axelera counts
it as 1 operation (1 TOPS = 10¹² MAC/s), so the int8 peaks are twice its TOPS.

Peaks and bandwidths are the whole processor's, on all its cores. The DPU computes in float18 whatever the program's
float type, so `fp32` is the peak of all float programs; matmuls run on the MVM (`int8`).

## Metis

Written by [calibrate.py](../benchmarks/calibrate.py) (`--arch metis`) on one card at 800 MHz, from the
AI cores' cycle counters (without the host or PCIe). The script needs only the Voyager SDK, not docc, so it can
calibrate the model of another generation on its card too (see [Adding a generation](#adding-a-generation)).

| Field | Value | How |
|---|---|---|
| `calibration.compute.int8` | 166,943,759 | 20.9 TMAC/s per core × 4, int8 matmuls in L1 with 2048 × 512 weights (`mvm`); see below |
| `calibration.compute.fp32` | 204,800 | 64 lanes × 1 instruction per cycle × 800 MHz × 4 cores: independent DPU instructions take 0.95 cycles (`dpu`); a dependent chain 3.3 |
| `calibration.memories.l1.bandwidth` | 610,784 | 152,696 per core × 4: a datapath's two IFDs and ODR (`l1`), 64 bytes per stream and cycle |
| `calibration.memories.l2.bandwidth` | 150,879 | L2 → L1 copies on all 4 cores (`l2`); 43,220 on one core, 81,070 on two |
| `calibration.memories.dram.bandwidth` | 43,454 | DDR → L1 copies on all 4 cores (`ddr`); 25,493 on one core, 31,981 on two |
| `calibration.launch_overhead` | 7.3 | A module copying one PWORD into L1 and back (`launch`) |
| `topology.cache_line_bytes` | 64 | Bytes an L1 stream moves per cycle |

The MVM reaches 39% of Axelera's 214 TOPS (428,000,000 FLOP/µs) from L1. A row costs the longer of its two L1
streams at 64 bytes per cycle, the K int8 it reads and the N float32 products it writes, plus about 8 cycles: 64.2
cycles at K × N = 1024 × 1024 (output-bound), 64.2 at 4096 × 256 (input-bound) and 40.2 at 2048 × 512, where both
take 32. The published peak matches one input PWORD per cycle against 1024 columns, 65,536 multiply-accumulates per
cycle (our reading; Axelera does not publish the MVM's geometry), which float32 products cannot stream out of. The
model holds what docc's matmuls, which write float32, reach.

## Adding a generation

A generation, such as Europa, is added by its model `axelera-<name>.json` (measured with `calibrate.py --arch <name>`
on its card once it has one), its name in `AXELERA_GENERATIONS`, an `Arch` with alto's name of it and whether its DPU
computes functions itself (`has_dpu_functions`), and its entry in `arches()`
([machine.cpp](../src/axelera/machine.cpp)).

## Metrics

The models leave `metrics` empty: the card has no PAPI counters, and the SDK's profiler reports device cycles only.
