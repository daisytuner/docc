#include "docc/target/axelera/target.h"

#include <filesystem>
#include <fstream>
#include <sdfg/data_flow/library_nodes/math/blas/blas_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/matmul_node.h>
#include <sdfg/plugins/targets.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>
#include <stdexcept>
#include "docc/target/axelera/analysis/block_copies.h"
#include "docc/target/axelera/codegen/code_generator.h"
#include "docc/target/axelera/passes/column_broadcast.h"
#include "docc/target/axelera/passes/float_contraction_check.h"
#include "docc/target/axelera/passes/gemm_batching.h"
#include "docc/target/axelera/passes/gemm_packing.h"
#include "docc/target/axelera/passes/library_node_mapping.h"
#include "docc/target/axelera/passes/matvec_expansion.h"
#include "docc/target/axelera/passes/short_contraction_unroll.h"
#include "docc/target/axelera/scheduling/loop_scheduler.h"
#include "docc/target/axelera/scheduling/sdfg_scheduler.h"

namespace docc::target::axelera {

namespace {

/// Writes the AxScript module; docc.axelera.device then builds it for the device with alto and runs it there.
std::string compile_axscript(sdfg::StructuredSDFG& sdfg, const CodegenRequest& request) {
    if (!request.instrumentation_mode.empty() || request.capture_args) {
        throw std::runtime_error("The Axelera target supports neither instrumentation nor argument capture");
    }
    std::filesystem::path folder(request.output_folder);
    std::filesystem::create_directories(folder);
    auto module_path = folder / (sdfg.name() + ".axs.py");
    if (!request.reuse_sources || !std::filesystem::exists(module_path)) {
        std::ofstream(module_path) << codegen::generate_axscript(sdfg, *request.options);
    }
    return module_path.string();
}

DoccTarget axelera_target = {
    .short_name = "axelera",
    .apply_additional_compile_options = nullptr,
    .apply_expand_time_mapping =
        [](sdfg::builder::StructuredSDFGBuilder& builder,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const TargetOptions& options) {
            passes::FloatContractionCheckPass(options.contraction_precision).run_pass(builder, analysis_manager);
            bool changed = passes::ColumnBroadcastPass().run_pass(builder, analysis_manager);
            // The MVM, the transposer and the RISC-V run what the generic expansion would lower into loops.
            return passes::LibraryNodeMappingPass().run_pass(builder, analysis_manager) || changed;
        },
    .lift_einsums = true,
    // Datapaths, buffers and the plan need every size at compile time.
    .symbolic_shapes = false,
    .apply_pre_precision_mapping =
        [](sdfg::builder::StructuredSDFGBuilder& builder,
           sdfg::analysis::AnalysisManager& analysis_manager,
           const TargetOptions&) {
            // Before Ozaki splits them: matrix-vector products run on datapaths in float32, as the MVM reuses none of
            // their weights; contractions shorter than a PWORD run on the vector unit, as the MVM needs whole PWORDs of
            // K; packing pads the arguments of the others.
            bool unrolled = passes::MatVecExpansionPass().run_pass(builder, analysis_manager);
            unrolled |= passes::ShortContractionUnrollPass().run_pass(builder, analysis_manager);
            // A loop of GEMMs over a batch as one batched matmul, which the precision pass leaves to the target.
            unrolled |= passes::GemmBatchingPass().run_pass(builder, analysis_manager);
            return passes::GemmPackingPass().run_pass(builder, analysis_manager) || unrolled;
        },
    .precision =
        {
            .literal_float = "float32",
            // The MVM multiplies int8 exactly and the DPU computes in float18. Ozaki slices each operand as finely as
            // its own type needs, at most as float18's 11 significant bits (with 2 guard bits): two 7-bit slices and
            // three int8 matmuls for float32 and 16-bit floats, neither lossy nor emulating precision the DPU rounds
            // away, one for FP8.
            .default_contraction = "ozaki1",
            // The DPU rounds every result, its fma too: a multiplication feeding an addition rounds the product.
            .fuse_fma = false,
            // The DPU divides by multiplying with a reciprocal from its lookup tables, a dozen instructions: dividing
            // by a row's norm in every element recomputes it for every PWORD. Bit for bit the same once per row.
            .reciprocal_math = true,
            // The DPU has no Double, floor or exact powers of two: the Ozaki slices and scales are computed in Float.
            .direct_rescaling = true,
            .contraction_bits = 13,
            // float18 has no subnormals: below 2^-62, Float's smallest normal included, it flushes to zero, which
            // would leave the scale of an all-zero row zero and its reciprocal infinite.
            .contraction_min_normal = 0x1p-62,
            // The cores store int8, float16 and float32, but datapaths compute from float32 buffers only: narrower
            // floats, like FP8, compute in Float after the contraction precision has sliced them by their own types.
            .widened_float_types = {sdfg::types::PrimitiveType::Half, sdfg::types::PrimitiveType::BFloat},
        },
    .scheduling =
        {
            .unroll = analysis::unrolls,
            .max_unroll = analysis::MAX_UNROLL,
            .create_sdfg_scheduler =
                [](const TargetOptions&) -> std::unique_ptr<sdfg::passes::scheduler::SDFGScheduler> {
                return std::make_unique<scheduling::SDFGScheduler>();
            },
            .create_loop_schedulers =
                [](const TargetOptions&) -> std::vector<std::shared_ptr<sdfg::passes::scheduler::LoopScheduler>> {
                return {std::make_shared<scheduling::LoopScheduler>()};
            },
        },
    .artifact =
        {
            .file = "{name}.axs.py",
            .kind = ArtifactKind::PythonModule,
            .loader = "docc.axelera.device:load",
            .build = "docc.axelera.device:build",
            .compile = compile_axscript,
        },
};

} // namespace

DoccTarget& target() {
    return axelera_target;
}

} // namespace docc::target::axelera
