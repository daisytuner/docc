#include "py_structured_sdfg.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>

#include <dlfcn.h>
#if defined(__linux__)
#include <link.h>
#endif
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <sdfg/analysis/analysis.h>
#include <sdfg/analysis/type_analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/code_motion/code_motion.h>
#include <sdfg/codegen/code_generators/cpp_code_generator.h>
#include <sdfg/codegen/instrumentation/arg_capture_plan.h>
#include <sdfg/codegen/instrumentation/instrumentation_plan.h>
#include <sdfg/codegen/loop_report.h>
#include <sdfg/einsum/einsum.h>
#include <sdfg/fp_math/passes/approximate_math.h>
#include <sdfg/fp_math/passes/contraction_precision.h>
#include <sdfg/fp_math/passes/float_widening.h>
#include <sdfg/fp_math/passes/fma_fusion.h>
#include <sdfg/fp_math/passes/reciprocal_math.h>
#include <sdfg/loops/passes/loop_normal_form.h>
#include <sdfg/parallelization/passes/auto_parallelization.h>
#include <sdfg/passes/dataflow/dead_data_elimination.h>
#include <sdfg/passes/dataflow/tensor_to_pointer_conversion.h>
#include <sdfg/passes/dot_expansion_pass.h>
#include <sdfg/passes/memory/buffer_forwarding_pass.h>
#include <sdfg/passes/memory/scalar_replacement.h>
#include <sdfg/passes/offloading/device_buffer_reuse_pass.h>
#include <sdfg/passes/pipeline.h>
#include <sdfg/passes/rpc/rpc_scheduling_pass.h>
#include <sdfg/passes/structured_control_flow/common_assignment_elimination.h>
#include <sdfg/passes/structured_control_flow/condition_elimination.h>
#include <sdfg/passes/structured_control_flow/pointer_evolution.h>
#include <sdfg/passes/structured_control_flow/while_to_for_conversion.h>
#include <sdfg/passes/symbolic/symbol_evolution.h>
#include <sdfg/passes/symbolic/symbol_promotion.h>
#include <sdfg/passes/symbolic/symbol_propagation.h>
#include <sdfg/passes/targets/device_residency.h>
#include <sdfg/reordering/reordering.h>
#include <sdfg/scheduling/loops/loop_scheduling_pass.h>
#include <sdfg/scheduling/target_scheduling.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/targets/cuda/passes/cuda_library_node_rewriter_pass.h>
#include <sdfg/targets/gpu/passes/lanes_map_predication.h>
#include <sdfg/targets/gpu/passes/reduction_shared_memory_delinearization.h>

#include <sdfg/helpers/helpers.h>
#include <sdfg/passes/statistics.h>
#include <sdfg/visualizer/dot_visualizer.h>

#include <chrono>
#include <docc/target/docc_target.h>

#include "docc/compile/src_file_compiler.h"
#include "docc/compile/src_file_compiler_builder.h"
#include "docc/util/docc_paths.h"
#include "sdfg/passes/dataflow/tasklet_fusion.h"
#include "sdfg/passes/memory/tensor_allocation_size_inference.h"
#include "sdfg/passes/offloading/data_transfer_minimization_pass.h"
#include "sdfg/passes/redundant_load_elimination_pass.h"
#include "sdfg/passes/redundant_zero_init_elimination_pass.h"
#include "sdfg/passes/rpc/daisytuner_rpc_context.h"
#include "sdfg/passes/rpc/rpc_context.h"
#include "sdfg/passes/schedules/expansion_pass.h"
#include "sdfg/passes/targets/target_mapping_pass.h"
#include "sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h"
#include "sdfg/targets/cuda/passes/cuda_library_node_expansion_pass.h"
#include "sdfg/targets/rocm/passes/rocm_library_node_expansion_pass.h"
#include "sdfg/util/offloading_instrumentation_plan.h"

#ifdef DOCC_HAS_TARGET_ET
#include <docc/target/et/target.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

#if defined(__linux__)
namespace {

// If a library with SONAME libopenblas.so.0 is already loaded in the current
// process (e.g. bundled by ARM64 PyTorch), return its path so we link against
// it directly instead of generic -lblas. Otherwise, Ubuntu's libblas.so.3
// wrapper (which itself has DT_NEEDED: libopenblas.so.0) would be wired by
// ld.so into the already-loaded OpenBLAS of a different version/threading ABI.
std::optional<std::filesystem::path> find_loaded_openblas() {
    void* handle = dlopen("libopenblas.so.0", RTLD_NOLOAD | RTLD_LAZY);
    if (!handle) {
        return std::nullopt;
    }

    std::optional<std::filesystem::path> result;
    if (dlsym(handle, "cblas_sgemm") != nullptr && dlsym(handle, "cblas_dgemm") != nullptr &&
        dlsym(handle, "cblas_sdot") != nullptr && dlsym(handle, "cblas_ddot") != nullptr) {
        struct link_map* lm = nullptr;
        if (dlinfo(handle, RTLD_DI_LINKMAP, &lm) == 0 && lm && lm->l_name && lm->l_name[0] != '\0') {
            std::filesystem::path lib_path(lm->l_name);
            if (std::filesystem::exists(lib_path)) {
                result = std::move(lib_path);
            }
        }
    }

    dlclose(handle);
    return result;
}

} // namespace
#endif

PyStructuredSDFG::PyStructuredSDFG(sdfg::plugins::Context& ctx, std::unique_ptr<sdfg::StructuredSDFG>& sdfg)
    : docc_context_(ctx), sdfg_(std::move(sdfg)) {
    // Seed options with the registered defaults; the frontend overrides via set_option.
    for (const auto& [key, spec] : docc_context_.option_registry().options()) {
        options_.set(key, spec.default_value);
    }
}

void PyStructuredSDFG::set_option(const std::string& key, pybind11::object value) {
    // The registry-validated, type-coercing logic now lives on sdfg::Options.
    options_.set_option(docc_context_.option_registry(), key, value.cast<sdfg::OptionValue>());
}

PyStructuredSDFG PyStructuredSDFG::parse(sdfg::plugins::Context& ctx, const std::string& sdfg_text) {
    json j = json::parse(sdfg_text);
    sdfg::serializer::JSONSerializer serializer;
    auto sdfg = serializer.deserialize(j);

    return PyStructuredSDFG(ctx, sdfg);
}

PyStructuredSDFG PyStructuredSDFG::from_file(sdfg::plugins::Context& ctx, const std::string& file_path) {
    std::ifstream sdfg_file(file_path);
    if (!sdfg_file.is_open()) {
        throw std::runtime_error("Failed to open SDFG file: " + file_path);
    }

    json j;
    sdfg_file >> j;
    sdfg::serializer::JSONSerializer serializer;
    auto sdfg = serializer.deserialize(j);

    return PyStructuredSDFG(ctx, sdfg);
}

PyStructuredSDFG PyStructuredSDFG::from_sdfg(sdfg::plugins::Context& ctx, std::unique_ptr<sdfg::StructuredSDFG> sdfg) {
    return PyStructuredSDFG(ctx, sdfg);
}

std::string PyStructuredSDFG::name() const {
    return sdfg_->name();
}

void PyStructuredSDFG::set_output_dir(const std::filesystem::path& dir) {
    sdfg_->add_metadata("output_dir", dir.string());
}

sdfg::plugins::Context& PyStructuredSDFG::docc_context() const {
    return docc_context_;
}

const sdfg::types::IType& PyStructuredSDFG::return_type() const {
    return sdfg_->return_type();
}

std::unique_ptr<sdfg::types::IType> PyStructuredSDFG::declaration(const std::string& name) const {
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);
    return analysis_manager.get<sdfg::analysis::TypeAnalysis>().declaration(name).clone();
}

sdfg::types::TypeID PyStructuredSDFG::kind(const std::string& name) const {
    return sdfg_->kind(name);
}

sdfg::types::StorageType PyStructuredSDFG::storage_type(const std::string& name) const {
    return sdfg_->storage_type(name);
}

const sdfg::types::IType& PyStructuredSDFG::value_type(const std::string& name) const {
    return sdfg_->value_type(name);
}
bool PyStructuredSDFG::exists(const std::string& name) const {
    return sdfg_->exists(name);
}

bool PyStructuredSDFG::is_argument(const std::string& name) const {
    return sdfg_->is_argument(name);
}

bool PyStructuredSDFG::is_transient(const std::string& name) const {
    return sdfg_->is_transient(name);
}

std::vector<std::string> PyStructuredSDFG::arguments() const {
    return sdfg_->arguments();
}

pybind11::dict PyStructuredSDFG::containers() const {
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);
    auto& type_analysis = analysis_manager.get<sdfg::analysis::TypeAnalysis>();
    pybind11::dict result;
    for (const auto& name : sdfg_->containers()) {
        result[name.c_str()] = pybind11::cast(type_analysis.declaration(name).clone());
    }
    return result;
}

void PyStructuredSDFG::validate() {
    sdfg_->validate();
}

void PyStructuredSDFG::einsum() {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("einsum");
    sdfg::builder::StructuredSDFGBuilder builder_opt(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);
    sdfg::einsum::lift_contractions(builder_opt, analysis_manager);
    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}

void PyStructuredSDFG::approximate_math() {
    sdfg::builder::StructuredSDFGBuilder builder(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);
    sdfg::fp_math::ApproximateMathPass pass;
    pass.run(builder, analysis_manager);
}

void PyStructuredSDFG::widen_floats(const std::vector<sdfg::types::PrimitiveType>& types) {
    sdfg::builder::StructuredSDFGBuilder builder(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);
    sdfg::fp_math::FloatWidening pass({types.begin(), types.end()});
    pass.run(builder, analysis_manager);
}

void PyStructuredSDFG::expand() {
    docc::target::TargetOptions opt{.target = "none", .category = "", .remote_tuning = false};
    expand(opt);
}

void PyStructuredSDFG::expand(const std::string& target, const std::string& category) {
    docc::target::TargetOptions options{target, category, /*transfer_tuning=*/false};
    expand(options);
}

void PyStructuredSDFG::expand(const docc::target::TargetOptions& options) {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("expand");
    sdfg::builder::StructuredSDFGBuilder builder_opt(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);
    auto* target = docc_context_.get_target_handler(options.target);

    // Results that are views of intermediates are computed in place rather than copied. The runtime allocates the
    // results the frontends name, as PyTorch's output arguments or NumPy's return arguments.
    std::set<std::string> results;
    if (auto* outputs = sdfg_->metadata_if_exists("output_args")) {
        std::stringstream names(*outputs);
        for (std::string name; std::getline(names, name, ',');) {
            results.insert(name);
        }
    }
    for (auto& argument : sdfg_->arguments()) {
        if (argument.starts_with("_docc_ret_")) {
            results.insert(argument);
        }
    }
    sdfg::passes::BufferForwardingPass buffer_forwarding(std::move(results));
    buffer_forwarding.run(builder_opt, analysis_manager);

    // Tensor layouts are lost on expansion, so record buffer sizes for offloading first
    sdfg::passes::TensorAllocationSizeInference tensor_allocation_size_inference;
    tensor_allocation_size_inference.run(builder_opt, analysis_manager);

    // The runtime converts arguments of the widened float types at the boundary.
    sdfg::fp_math::lower_precision(builder_opt, analysis_manager, options, target, /*widen_floats=*/true);

    if (target) {
        if (auto target_expand = target->safe_apply_expand_time_mapping_fn_get()) {
            target_expand(builder_opt, analysis_manager, options);
        }
    }

    // Special expansion for einsum, because it can cut blocks apart manually, and the new expansion is not capable of
    // doing that generically
    sdfg::passes::Pipeline einsum_expand_pipe("EinsumExpansion");
    einsum_expand_pipe.register_pass<sdfg::einsum::EinsumExpansionPass>();
    einsum_expand_pipe.run(builder_opt, analysis_manager);

    // Expand Math library nodes
    sdfg::passes::LibraryNodeExpansionPass math_expand(options_);
    math_expand.run(builder_opt, analysis_manager);

    sdfg::passes::TensorToPointerConversionPass tensor_to_pointer_conversion_pass;
    tensor_to_pointer_conversion_pass.run(builder_opt, analysis_manager);

    // Workaround until built-in targets are supported by the above mechanism
    sdfg::passes::DotExpansionPass dot_expansion_pass;
    dot_expansion_pass.run(builder_opt, analysis_manager);
    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}


void PyStructuredSDFG::simplify(const docc::target::TargetOptions& options) {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("simplify");
    sdfg::builder::StructuredSDFGBuilder builder_opt(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);

    // Optimization Pipelines
    sdfg::passes::Pipeline dataflow_simplification = sdfg::passes::Pipeline::dataflow_simplification();
    sdfg::passes::Pipeline symbolic_simplification = sdfg::passes::Pipeline::symbolic_simplification();
    sdfg::passes::Pipeline dce = sdfg::passes::Pipeline::dead_code_elimination();
    sdfg::passes::Pipeline memlet_combine = sdfg::passes::Pipeline::memlet_combine();
    sdfg::passes::Pipeline ce = sdfg::passes::Pipeline::constant_elimination();
    sdfg::passes::DeadDataElimination dde;
    sdfg::passes::SymbolPropagation symbol_propagation_pass;

    // Promote tasklets into symbolic assignments
    sdfg::passes::SymbolPromotion symbol_promotion_pass;
    symbol_promotion_pass.run(builder_opt, analysis_manager);

    // Minimize SDFG by fusing blocks, tasklets and sequences
    dataflow_simplification.run(builder_opt, analysis_manager);
    dde.run(builder_opt, analysis_manager);
    dce.run(builder_opt, analysis_manager);
    ce.run(builder_opt, analysis_manager);

    // Minimize SDFG by fusing symbolic expressions
    symbolic_simplification.run(builder_opt, analysis_manager);
    dde.run(builder_opt, analysis_manager);
    dce.run(builder_opt, analysis_manager);
    ce.run(builder_opt, analysis_manager);

    /***** Structured Loops *****/

    // Unify continue/break inside branches
    {
        sdfg::passes::CommonAssignmentElimination common_assignment_elimination;
        bool applies = false;
        do {
            applies = false;
            applies |= common_assignment_elimination.run(builder_opt, analysis_manager);
        } while (applies);
        dde.run(builder_opt, analysis_manager);
        dce.run(builder_opt, analysis_manager);
        ce.run(builder_opt, analysis_manager);
        symbolic_simplification.run(builder_opt, analysis_manager);
    }

    // Convert loops into structured loops
    sdfg::passes::WhileToForConversion for_conversion_pass;
    for_conversion_pass.run(builder_opt, analysis_manager);

    // Propagate for simpler indvar usage
    symbol_propagation_pass.run(builder_opt, analysis_manager);

    // Eliminate redundant branches
    {
        bool applies = false;
        sdfg::passes::ConditionEliminationPass condition_elimination_pass;
        do {
            applies = false;
            applies |= condition_elimination_pass.run(builder_opt, analysis_manager);
        } while (applies);
    }

    // Normalize loop condition and update (run twice)
    sdfg::loops::LoopNormalFormPass loop_normalization_pass;
    loop_normalization_pass.run(builder_opt, analysis_manager);

    // Dead code elimination
    symbol_propagation_pass.run(builder_opt, analysis_manager);
    dde.run(builder_opt, analysis_manager);
    dce.run(builder_opt, analysis_manager);
    ce.run(builder_opt, analysis_manager);

    // Eliminate symbols correlated to loop iterators
    // sdfg::passes::SymbolEvolution symbol_evolution_pass;
    // symbol_evolution_pass.run(builder_opt, analysis_manager);
    // symbol_propagation_pass.run(builder_opt, analysis_manager);
    // dde.run(builder_opt, analysis_manager);
    // dce.run(builder_opt, analysis_manager);


    /***** Data Parallelism *****/

    // Combine address calculations in memlets
    memlet_combine.run(builder_opt, analysis_manager);

    // Replace small heap allocations with scalars, now that views of them are folded into their memlets, and fold the
    // copies of the new scalars, such as a selector loaded through one, into the symbols they are
    sdfg::passes::ScalarReplacement scalar_replacement_pass;
    if (scalar_replacement_pass.run(builder_opt, analysis_manager)) {
        symbol_promotion_pass.run(builder_opt, analysis_manager);
        symbol_propagation_pass.run(builder_opt, analysis_manager);
        dde.run(builder_opt, analysis_manager);
        dce.run(builder_opt, analysis_manager);
    }

    // Move code out of loops where possible
    auto code_motion = sdfg::code_motion::pipeline();
    code_motion.run(builder_opt, analysis_manager);

    // Convert pointer-based iterators to indvar usage
    sdfg::passes::PointerEvolution pointer_evolution_pass;
    pointer_evolution_pass.run(builder_opt, analysis_manager);
    loop_normalization_pass.run(builder_opt, analysis_manager);

    // Dead code elimination
    symbol_propagation_pass.run(builder_opt, analysis_manager);
    dce.run(builder_opt, analysis_manager);
    dde.run(builder_opt, analysis_manager);
    ce.run(builder_opt, analysis_manager);

    // Convert for loops into maps and reductions
    sdfg::parallelization::AutoParallelization map_conversion_pass;
    map_conversion_pass.run(builder_opt, analysis_manager);

    // Move code out of maps where possible
    code_motion.run(builder_opt, analysis_manager);

    // Dead code elimination
    dde.run(builder_opt, analysis_manager);
    dce.run(builder_opt, analysis_manager);
    ce.run(builder_opt, analysis_manager);
    dataflow_simplification.run(builder_opt, analysis_manager);

    if (options.use_new_fusion_in_simplify) {
        dump_debug("py3.1.pre-fusion");

        // New Map Fusion, simpler than previous, but what it can do should be cheaper to do
        sdfg::reordering::loop_fusion::LoopFusionPass map_fusion_by_domain_pass({.allow_init_hoist = false});
        map_fusion_by_domain_pass.run(builder_opt, analysis_manager);

        dump_debug("py3.2.post-fusion");

        // Cleanup of artifacts of MapFusion
        dde.run(builder_opt, analysis_manager);
        dce.run(builder_opt, analysis_manager);
        ce.run(builder_opt, analysis_manager);
        sdfg::passes::Pipeline block_fusion("BlockFusion");
        block_fusion.register_pass<sdfg::passes::BlockFusionPass>();
        block_fusion.run(builder_opt, analysis_manager);

        sdfg::passes::RedundantLoadEliminationPass rle;
        rle.run(builder_opt, analysis_manager);
        dde.run(builder_opt, analysis_manager);
        ce.run(builder_opt, analysis_manager);
        sdfg::passes::TaskletFusionPass task_fuse_pass;
        task_fuse_pass.run(builder_opt, analysis_manager);
    }

    // Fuse maps (no init-into-reduction hoisting in simplify; reserved for the final
    // normalize() map-fusion run so loop distribution and fusion do not fight)
    auto map_fusion = sdfg::reordering::map_fusion(false, false);
    map_fusion.run(builder_opt, analysis_manager);

    // Fusion places producers inside their consumers' loops, and its clean-up removes the temporaries between them:
    // code that does not depend on a loop may move out of it now
    code_motion.run(builder_opt, analysis_manager);

    // Fuse multiplications feeding additions into FMAs, or split all FMAs, as the user or the target chooses
    auto* target = docc_context_.get_target_handler(options.target);
    sdfg::fp_math::fuse_fmas(builder_opt, analysis_manager, options, target);
    // Divide by reciprocals, as the user or the target chooses
    sdfg::fp_math::reciprocal_math(builder_opt, analysis_manager, options, target);

    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}

constexpr bool DEBUG_SDFG_DUMPS = true;

void PyStructuredSDFG::dump_debug(const std::string& type, bool dump_dot, bool dump_json) {
    if constexpr (DEBUG_SDFG_DUMPS) {
        auto* dir = sdfg_->metadata_if_exists("output_dir");

        if (dir) {
            dump(*dir, type, dump_dot, dump_json);
        }
    }
}

void PyStructuredSDFG::dump(
    const std::filesystem::path& path,
    const std::string& type,
    bool dump_dot,
    bool dump_json,
    bool record_for_instrumentation
) {
    fs::path build_path(path);
    if (!fs::exists(build_path)) {
        fs::create_directories(build_path);
    }

    // Add metadata to SDFG
    auto typeSuffix = type.empty() ? "" : ("." + type);
    auto suffixedName = sdfg_->name() + typeSuffix;

    if (dump_json) {
        fs::path sdfg_file = build_path / (suffixedName + ".json");

        // Dump json
        sdfg::serializer::JSONSerializer serializer;
        nlohmann::json j = serializer.serialize(*this->sdfg_);

        std::ofstream ofs(sdfg_file);
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open file: " + sdfg_file.string());
        }
        ofs << j.dump(2);
        ofs.close();

        if (record_for_instrumentation) {
            fs::path features_file = build_path / (suffixedName + ".npz");
            fs::path arg_captures_path = build_path / "arg_captures";
            sdfg_->add_metadata("sdfg_file", sdfg_file.string());
            sdfg_->add_metadata("arg_capture_path", arg_captures_path.string());
            sdfg_->add_metadata("features_file", features_file.string());
            sdfg_->add_metadata("opt_report_file", (build_path / (suffixedName + ".opt_report.json")).string());
        }
    }

    if (dump_dot) {
        auto dot_file = build_path / (suffixedName + ".dot");
        sdfg::visualizer::DotVisualizer::writeToFile(*sdfg_, &dot_file);
    }
}

void PyStructuredSDFG::schedule(const std::string& target, const std::string& category, bool remote_tuning) {
    docc::target::TargetOptions topts = {.target = target, .category = category, .remote_tuning = remote_tuning};
    schedule(topts);
}
void PyStructuredSDFG::schedule(const docc::target::TargetOptions& options, bool schedule_loops, bool normalize) {
    if (options.target == "none") {
        return;
    }
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("schedule");

    sdfg::builder::StructuredSDFGBuilder builder(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);

    // Arg-capture mode pretends to schedule for the target but keeps all execution on the host.
    sdfg::scheduling::ScheduleConfig config{
        .normalize = normalize,
        .schedule_loops = schedule_loops,
        // The SDFG in the target's normal form, as tools such as the gym and cutout scripts read it.
        .on_normal_form = [this](const sdfg::StructuredSDFG&) {
            dump_debug("py4.norm");
        }
    };

    if (options.remote_tuning) {
        config.remote_tuning = [this, &options, schedule_loops](bool remote_normalize) {
            return std::make_unique<sdfg::passes::scheduler::RpcOptimizationPass>(
                docc_context_,
                sdfg::passes::rpc::DaisytunerRpcContext::from_docc_config(),
                options,
                remote_normalize,
                schedule_loops
            );
        };
    }

    sdfg::scheduling::schedule(docc_context_, builder, analysis_manager, options, config);

    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}

bool PyStructuredSDFG::promote_device_residency(bool is_rocm) {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("promote_device_residency");

    bool promoted = sdfg::passes::promote_device_residency(*sdfg_, is_rocm);

    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
    return promoted;
}

struct SnippetMetadata {
    std::string name;
    std::string extension;
};

std::string docc_backend_compiler() {
    const char* env_compiler = std::getenv("DOCC_BACKEND_COMPILER");
    if (env_compiler) {
        return std::string(env_compiler);
    } else {
        // Platform-specific compiler selection
#ifndef DOCC_CXX_COMPILER
#if defined(__APPLE__)
#define DOCC_CXX_COMPILER "clang++"
#elif defined(__linux__)
#define DOCC_CXX_COMPILER "clang++-21"
#else
#error "Unsupported platform"
#endif
#endif
        return DOCC_CXX_COMPILER;
    }
}

std::string PyStructuredSDFG::compile(
    const std::string& output_folder,
    const std::string& target,
    const std::string& instrumentation_mode,
    bool capture_args,
    bool debug_build,
    int threads,
    bool reuse_sources
) const {
    fs::path build_path(output_folder);
    if (!fs::exists(build_path)) {
        fs::create_directories(build_path);
    }

    // A target with its own code generator writes its artifact in place of the C++ library.
    if (auto* handler = docc_context_.get_target_handler(target)) {
        if (auto* artifact = handler->safe_get_artifact()) {
            docc::target::CodegenRequest request{
                .output_folder = output_folder,
                .instrumentation_mode = instrumentation_mode,
                .capture_args = capture_args,
                .debug_build = debug_build,
                .threads = threads,
                .reuse_sources = reuse_sources,
                .options = &options_,
            };
            return artifact->compile(*sdfg_, request);
        }
    }

    fs::path header_path = build_path / (sdfg_->name() + ".h");
    fs::path source_path = build_path / (sdfg_->name() + ".cpp");

    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);

    sdfg::builder::StructuredSDFGBuilder builder_opt(*sdfg_);

    // Prepare already-scheduled graphs before instrumentation and code generation.
    sdfg::gpu::ReductionSharedMemoryDelinearization reduction_buffers;
    reduction_buffers.run(builder_opt, analysis_manager);
    sdfg::gpu::LanesMapPredication lanes_predication;
    lanes_predication.run(builder_opt, analysis_manager);

    // Instrumentation plan
    std::unique_ptr<sdfg::codegen::InstrumentationPlan> instrumentation_plan;
    if (instrumentation_mode.empty()) {
        instrumentation_plan = sdfg::codegen::InstrumentationPlan::none(*sdfg_);
    } else if (instrumentation_mode == "ols") {
        bool sampling = options_.get(sdfg::codegen::INSTRUMENTATION_ADAPTIVE_SAMPLING, false);
        instrumentation_plan = sdfg::codegen::InstrumentationPlan::outermost_loops_plan(*sdfg_, true, sampling);
        sdfg::auto_util::add_offloading_instrumentations(*instrumentation_plan, *sdfg_);
    } else if (instrumentation_mode == "ols_tuned") {
        bool sampling = options_.get(sdfg::codegen::INSTRUMENTATION_ADAPTIVE_SAMPLING, false);
        instrumentation_plan =
            sdfg::codegen::InstrumentationPlan::provenance_grouped_outermost_loops_plan(*sdfg_, true, sampling);
        sdfg::auto_util::add_offloading_instrumentations(*instrumentation_plan, *sdfg_);
    } else {
        throw std::runtime_error("Unsupported instrumentation plan: " + instrumentation_mode);
    }

    // Argument capture plan
    std::unique_ptr<sdfg::codegen::ArgCapturePlan> arg_capture_plan;
    if (capture_args) {
        arg_capture_plan = sdfg::codegen::ArgCapturePlan::outermost_loops_plan(*sdfg_);
    } else {
        arg_capture_plan = sdfg::codegen::ArgCapturePlan::none(*sdfg_);
    }

    // Find libraries relative to the module location
    std::shared_ptr<docc::util::DefaultDoccPaths> paths =
        docc::util::DefaultDoccPaths::from_lib_location(docc::util::find_lib_location());


    auto backend_compiler_exec = docc_backend_compiler();

    docc::compile::SrcFileCompilerBuilder compile_builder;
    compile_builder.set_compiler(backend_compiler_exec)
        .set_from_paths(paths)
        .set_src_extension("cpp")
        .set_bin_extension("so")
        .set_output_dir(build_path)
        .add_common_option("-fPIC")
        .add_common_option("-fstack-protector-strong")
        .add_common_option("-D_FORTIFY_SOURCE=3")
        .add_common_option("-O3")
        // C/C++ codegen for memlets may generate code that violates strict aliasing rules, so we disable it.
        .add_common_option("-fno-strict-aliasing")
        .add_common_option("-march=native")
        .add_common_option("-mtune=native")
        .add_common_option("-mprefer-vector-width=512")
        .add_common_option("-ffp-contract=fast")
        .add_common_option("-fassociative-math")
        .add_common_option("-freciprocal-math")
        .add_common_option("-fno-signed-zeros")
        .add_compile_option("-funroll-loops")
        .add_compile_option("-std=c++20")
        // Disable warnings that are produced by if/else and extra brackets from our symbolic expressions
        .add_compile_option("-Wno-parentheses-equality")
        .add_link_option("-shared")
        .add_link_option("-ldaisy_rtl")
        .add_link_option("-lm")
        .add_link_option("-lstdc++");

    if (debug_build) {
        compile_builder.add_common_option("-g");
    }

#if defined(__APPLE__)
    compile_builder.add_include_path("/opt/homebrew/include");
    compile_builder.add_library_path("/opt/homebrew/lib");
    compile_builder.add_link_option("-framework Accelerate");
#elif defined(__linux__)
    if (auto openblas_path = find_loaded_openblas()) {
        compile_builder.add_library_path(openblas_path->parent_path(), /*is_rpath=*/true);
        compile_builder.add_link_option("-l:" + openblas_path->filename().string());
    } else {
        compile_builder.add_link_option("-lblas");
    }
#else
    compile_builder.add_link_option("-lblas");
#endif

    if (auto* target_handler = docc_context_.get_target_handler(target)) {
        if (auto add_opts = target_handler->safe_apply_additional_compile_options_fn_get()) {
            add_opts(compile_builder);
        }
    }

#if defined(__linux__) && defined(__x86_64__)
    // On CPUs with AVX-NE-CONVERT (e.g. Arrow Lake, Lunar Lake, Sierra Forest), -march=native lets clang (at least
    // up to 21) vectorize bf16 arithmetic into a v16bf16 broadcast it cannot select, aborting with "error in backend:
    // Cannot select: X86ISD::VBROADCAST". Without the extension, bf16 conversions are lowered with integer ops.
    // Checks the backend compiler rather than __clang__, which describes the compiler docc itself was built with.
    if (fs::path(backend_compiler_exec).filename().string().find("clang") != std::string::npos) {
        compile_builder.add_common_option("-mno-avxneconvert");
    }

    // Approximate math lets the CPU targets' loops call glibc's vector math library, whose functions err by a few ulp
    // where libm's round correctly; vectorizing calls needs them not to set errno. GPU targets use device intrinsics.
    bool cpu_target = target == "none" || target == "sequential" || target == "openmp";
    if (cpu_target && sdfg::fp_math::uses_approximate_math(*sdfg_)) {
        compile_builder.add_compile_option("-fno-math-errno").add_compile_option("-fveclib=libmvec");
        compile_builder.add_link_option("-lmvec");
    }
#endif

    auto fcomp_handler = compile_builder.build();
    docc::compile::CodegenBuildPool pool((threads > 0) ? threads : std::thread::hardware_concurrency());

    std::shared_ptr<sdfg::codegen::CodeSnippetFactory> snippet_factory = fcomp_handler->create_snippet_factory(*sdfg_);

    // Opt-in to one-shot GPU context warmup at .so load time so that the
    // first kernel invocation does not pay the cold CUDA/HIP driver+context
    // init cost. The constructor runs inside ctypes.CDLL(lib_path) during
    // `program.compile()`, i.e. before any timed user call.
    sdfg::codegen::GlobalConstructor global_constructor = sdfg::codegen::GlobalConstructor::None;
    if (target == "cuda") {
        global_constructor = sdfg::codegen::GlobalConstructor::CUDA;
    }

    sdfg::codegen::CPPCodeGenerator generator(
        *sdfg_,
        analysis_manager,
        *instrumentation_plan,
        *arg_capture_plan,
        snippet_factory,
        /*externals_prefix=*/"",
        global_constructor
    );

    return fcomp_handler->process(generator, pool, "lib" + sdfg_->name(), reuse_sources);
}

std::string PyStructuredSDFG::metadata(const std::string& key) const {
    auto meta = sdfg_->metadata_if_exists(key);
    if (meta) {
        return *meta;
    } else {
        return "";
    }
}

void PyStructuredSDFG::add_metadata(const std::string& key, const std::string& value) {
    sdfg_->add_metadata(key, value);
}

pybind11::dict PyStructuredSDFG::loop_report() const {
    sdfg::builder::StructuredSDFGBuilder builder(*sdfg_);
    sdfg::analysis::AnalysisManager analysis_manager(*sdfg_, options_);

    sdfg::codegen::LoopReport report_visitor(builder, analysis_manager);
    report_visitor.visit();

    pybind11::dict result;
    for (const auto& [key, value] : report_visitor.report()) {
        result[key.c_str()] = value;
    }

    return result;
}

std::string PyStructuredSDFG::to_json() const {
    sdfg::serializer::JSONSerializer serializer;
    nlohmann::json j = serializer.serialize(*sdfg_);
    return j.dump();
}

std::string PyStructuredSDFG::to_dot() const {
    sdfg::visualizer::DotVisualizer viz(*sdfg_);
    viz.visualize();
    return viz.getStream().str();
}

std::string PyStructuredSDFG::to_cpp() const {
    // Clone the SDFG to avoid mutating the original during code generation.
    auto owner = sdfg_->clone();
    sdfg::StructuredSDFG& sdfg = *owner;

    sdfg::builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, options_);

    sdfg::gpu::ReductionSharedMemoryDelinearization reduction_buffers;
    reduction_buffers.run(builder, analysis_manager);
    sdfg::gpu::LanesMapPredication lanes_predication;
    lanes_predication.run(builder, analysis_manager);

    auto instrumentation_plan = sdfg::codegen::InstrumentationPlan::none(sdfg);
    auto arg_capture_plan = sdfg::codegen::ArgCapturePlan::none(sdfg);

    std::shared_ptr<sdfg::codegen::CodeSnippetFactory> snippet_factory =
        std::make_shared<sdfg::codegen::CodeSnippetFactory>();

    sdfg::codegen::CPPCodeGenerator
        generator(sdfg, analysis_manager, *instrumentation_plan, *arg_capture_plan, snippet_factory);
    generator.generate();

    std::ostringstream oss;
    // Header section
    oss << "#pragma once" << std::endl;
    oss << generator.includes().str() << std::endl;
    oss << generator.classes().str() << std::endl;

    // Source section
    oss << generator.globals().str() << std::endl;
    oss << generator.function_definition() << std::endl;
    oss << "{" << std::endl;
    oss << generator.main().str() << std::endl;
    oss << "}" << std::endl;

    return oss.str();
}
