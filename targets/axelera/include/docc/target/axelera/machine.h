#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <sdfg/options.h>
#include <sdfg/scheduling/machine_model/machine_model.h>

/**
 * @file
 * The single source of the Axelera hardware's constraints that docc plans and generates code for, in three groups:
 *
 * - the generations of AI processors, each an @ref Arch (so far Metis): the capacities of its processor model
 *   (processor-models/), whose levels the scheduler plans for, and of its AI cores' IMC;
 * - the AI core's architecture the generations share, which the AxScript the code generator emits is built around;
 * - the limits of alto, Axelera's compiler, which the AxScript must stay within.
 *
 * Budgets that divide a capacity between buffers derive from it here, so that they follow the processor models.
 */

namespace docc::target::axelera {

using namespace sdfg;

/// What an Axelera processor is, as docc schedules for it.
using MachineModel = sdfg::scheduling::machine_model::MachineModel;

// ---- The AI processors ----

/**
 * A generation of Axelera AI processors, as the GPU targets model an architecture (see gpu::GpuArch): its AI cores,
 * their memories and the MVM of each with its IMC, from its processor model (processor-models/axelera-<name>.json). A
 * compilation targets one, which @ref arch selects from its options. A generation is added by its processor model
 * (listed in AXELERA_GENERATIONS in CMakeLists.txt), an Arch and its entry in @ref arches.
 */
class Arch {
    std::string name_;
    std::string alto_generation_;
    bool dpu_functions_;

public:
    Arch(std::string name, std::string alto_generation, bool dpu_functions)
        : name_(std::move(name)), alto_generation_(std::move(alto_generation)), dpu_functions_(dpu_functions) {
    }

    Arch(const Arch&) = delete;
    Arch& operator=(const Arch&) = delete;

    /// The name the option axelera.arch and DOCC_AXELERA_ARCH take, such as "metis".
    const std::string& name() const {
        return name_;
    }

    /// alto's name of the generation (its HardwareGeneration), which the module declares as _docc_generation.
    const std::string& alto_generation() const {
        return alto_generation_;
    }

    /// The generation's processor model, which the target ships (processor-models/axelera-<name>.json), declared for
    /// the axelera target.
    const MachineModel& processor() const;

    /// AI cores of the processor.
    int64_t cores() const;

    /// The processor model with @p cores of its AI cores enabled.
    /// @throws std::invalid_argument unless the processor has @p cores AI cores
    MachineModel processor(int64_t cores) const;

    /// Bytes of L1 per AI core.
    int64_t l1_bytes() const;

    /// Bytes of L2 the AI cores share, less what alto reserves for itself.
    int64_t l2_bytes() const;

    /// Blocks of 64 x 64 int8 weights an AI core's IMC holds, in any arrangement.
    int64_t imc_blocks() const;

    /// Bytes of int8 weights an AI core's IMC holds: the processor model's tier dedicated to the MVM.
    int64_t imc_bytes() const;

    /// Largest reduction the MVM accumulates in one pass: all IMC blocks stacked along the reduction.
    int64_t max_mvm_reduction() const;

    /// L1 bytes the tiles of one staged datapath loop may take at a time: a quarter of L1 (STAGING_SHARE).
    int64_t staging_budget() const;

    /// What each contiguous chunk of a DMA costs on top of its bytes, in bytes the DMA moves in that time: the L1's
    /// `transfer_overhead_bytes` in the processor model. Measured on a Metis card, a copy of 512 rows of 4 PWORDs out
    /// of rows of 8 takes 490 us where all 8 contiguously take 13 us each way, about 0.97 us per chunk at 20 GB/s,
    /// 19 KiB. The plan's grids and the MVM's (see analysis::on_cores) pay it, so that a core's block of a row-major
    /// array splits its rows only where that pays.
    int64_t dma_chunk_bytes() const;

    /// L1 bytes of the source of one atomic.vector_transpose call: a quarter of L1. alto stages the source and the
    /// target of a call in L1 together.
    int64_t transpose_budget() const;

    /// Whether the DPU computes the functions neg, recip, rsqrt, sqrt, sin, cos, log2 and exp2 (alto's dpu_unary),
    /// besides its arithmetic, min, max and lane reductions; without, they are lowered to lookup tables (see
    /// legalize).
    bool has_dpu_functions() const {
        return dpu_functions_;
    }
};

/// Metis: four AI cores, each IMC 256 blocks, 32 MiB of L2, and no DPU functions.
const Arch& metis();


/// Every generation the target compiles for.
const std::vector<const Arch*>& arches();

/// The generation named @p name, case-insensitively and optionally prefixed with "axelera:"; nullptr if none is.
const Arch* parse_arch(std::string_view name);

/**
 * The generation a compilation targets: the option axelera.arch if set, else the environment variable
 * DOCC_AXELERA_ARCH, else Metis, the generation modules run on.
 * @throws std::invalid_argument if the one set names no generation
 */
const Arch& arch(const sdfg::Options& options);

/**
 * The AI cores a compilation splits its loops across: the option axelera.num_cores, or all AI cores of the generation
 * it targets if unset or 0.
 * @throws std::invalid_argument unless the generation it targets has that many
 */
int64_t num_cores(const sdfg::Options& options);

// ---- The AI core ----

/// Lanes of a PWORD, the vector unit every Axelera stream moves per beat. The processor models' SIMD width.
inline constexpr size_t PWORD_LANES = 64;

/// The share of an AI core's L1 the tiles of one staged datapath loop take: one in this many bytes. The rest holds
/// partial results and the other steps of a program.
inline constexpr int64_t STAGING_SHARE = 4;

/// Input feeders of a datapath; each streams one array.
inline constexpr size_t DATAPATH_IFDS = 2;
inline constexpr int64_t IFD_ODR_MAX_INNER_STRIDE = 127;
/// The largest stride of an IFD or ODR loop's outer dimension, in rows of the buffer it walks.
inline constexpr int64_t IFD_ODR_MAX_OUTER_STRIDE = 127;

// ---- alto ----

/// PWORDs one reduction datapath folds; alto cannot fit the DPU loops of much longer ones.
inline constexpr int64_t REDUCTION_CHUNK = 64;

} // namespace docc::target::axelera
