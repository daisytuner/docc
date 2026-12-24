#include "docc/mlir/mlir_program.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include <nlohmann/json_fwd.hpp>

#include "docc/compile/codegen_build_pool.h"
#include "docc/compile/src_file_compiler_builder.h"
#include "docc/mlir/execution_engine.h"
#include "mlir/IR/BuiltinOps.h"

#include "docc/compile/src_file_compiler.h"
#include "docc/lifting/module_to_sdfg.h"
#include "docc/util/docc_paths.h"
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/code_motion/code_motion.h"
#include "sdfg/codegen/code_generators/cpp_code_generator.h"
#include "sdfg/codegen/code_snippet_factory.h"
#include "sdfg/codegen/instrumentation/arg_capture_plan.h"
#include "sdfg/codegen/instrumentation/instrumentation_plan.h"
#include "sdfg/einsum/passes/einsum_passes.h"
#include "sdfg/fp_math/passes/approximate_math.h"
#include "sdfg/fp_math/passes/contraction_precision.h"
#include "sdfg/fp_math/passes/fma_fusion.h"
#include "sdfg/loops/passes/loop_normal_form.h"
#include "sdfg/options.h"
#include "sdfg/parallelization/passes/auto_parallelization.h"
#include "sdfg/passes/dataflow/dead_data_elimination.h"
#include "sdfg/passes/dataflow/tasklet_fusion.h"
#include "sdfg/passes/dataflow/tensor_to_pointer_conversion.h"
#include "sdfg/passes/dot_expansion_pass.h"
#include "sdfg/passes/expansion/library_node_expansion_pass.h"
#include "sdfg/passes/memory/buffer_forwarding_pass.h"
#include "sdfg/passes/memory/scalar_replacement.h"
#include "sdfg/passes/memory/tensor_allocation_size_inference.h"
#include "sdfg/passes/offloading/lanes_map_predication.h"
#include "sdfg/passes/offloading/reduction_shared_memory_delinearization.h"
#include "sdfg/passes/pipeline.h"
#include "sdfg/passes/redundant_load_elimination_pass.h"
#include "sdfg/passes/statistics.h"
#include "sdfg/passes/structured_control_flow/block_fusion.h"
#include "sdfg/passes/structured_control_flow/common_assignment_elimination.h"
#include "sdfg/passes/structured_control_flow/condition_elimination.h"
#include "sdfg/passes/structured_control_flow/pointer_evolution.h"
#include "sdfg/passes/structured_control_flow/while_to_for_conversion.h"
#include "sdfg/passes/symbolic/symbol_promotion.h"
#include "sdfg/passes/symbolic/symbol_propagation.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/reordering/passes/loop_fusion/loop_fusion_pass.h"
#include "sdfg/reordering/reordering.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_sdfg.h"
#include "sdfg/util/offloading_instrumentation_plan.h"
#include "sdfg/visualizer/dot_visualizer.h"

namespace docc {
namespace mlir {

void MLIRProgram::einsum(sdfg::StructuredSDFG& sdfg) {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("einsum");
    sdfg::builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, this->options_);
    sdfg::einsum::lift_contractions(builder, analysis_manager);
    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}

void MLIRProgram::expand(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options) {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("expand");
    sdfg::builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, this->options_);
    auto* target = this->docc_context_.get_target_handler(target_options.target);

    std::set<std::string> results;
    if (auto* outputs = sdfg.metadata_if_exists("output_args")) {
        std::stringstream names(*outputs);
        for (std::string name; std::getline(names, name, ',');) {
            results.insert(name);
        }
    }
    for (auto& argument : sdfg.arguments()) {
        if (argument.starts_with("_docc_ret_")) {
            results.insert(argument);
        }
    }
    sdfg::passes::BufferForwardingPass buffer_forwarding(std::move(results));
    buffer_forwarding.run(builder, analysis_manager);

    sdfg::passes::TensorAllocationSizeInference tensor_allocation_size_inference;
    tensor_allocation_size_inference.run(builder, analysis_manager);

    sdfg::fp_math::lower_precision(builder, analysis_manager, target_options, target, /*widen_floats=*/true);

    if (target) {
        if (auto target_expand = target->safe_apply_expand_time_mapping_fn_get()) {
            target_expand(builder, analysis_manager, target_options);
        }
    }

    sdfg::passes::Pipeline einsum_expand_pipe("EinsumExpansion");
    einsum_expand_pipe.register_pass<sdfg::einsum::EinsumExpansionPass>();
    einsum_expand_pipe.run(builder, analysis_manager);

    sdfg::passes::LibraryNodeExpansionPass math_expand(this->options_);
    math_expand.run(builder, analysis_manager);

    sdfg::passes::TensorToPointerConversionPass tensor_to_pointer_conversion_pass;
    tensor_to_pointer_conversion_pass.run(builder, analysis_manager);

    sdfg::passes::DotExpansionPass dot_expansion_pass;
    dot_expansion_pass.run(builder, analysis_manager);
    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}

void MLIRProgram::simplify(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options) {
    sdfg::passes::CompileStatistics::enter_stage_if_enabled("simplify");
    sdfg::builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, this->options_);

    sdfg::passes::Pipeline dataflow_simplification = sdfg::passes::Pipeline::dataflow_simplification();
    sdfg::passes::Pipeline symbolic_simplification = sdfg::passes::Pipeline::symbolic_simplification();
    sdfg::passes::Pipeline dce = sdfg::passes::Pipeline::dead_code_elimination();
    sdfg::passes::Pipeline memlet_combine = sdfg::passes::Pipeline::memlet_combine();
    sdfg::passes::Pipeline ce = sdfg::passes::Pipeline::constant_elimination();
    sdfg::passes::DeadDataElimination dde;
    sdfg::passes::SymbolPropagation symbol_propagation_pass;

    sdfg::passes::SymbolPromotion symbol_promotion_pass;
    symbol_promotion_pass.run(builder, analysis_manager);

    dataflow_simplification.run(builder, analysis_manager);
    dde.run(builder, analysis_manager);
    dce.run(builder, analysis_manager);
    ce.run(builder, analysis_manager);

    symbolic_simplification.run(builder, analysis_manager);
    dde.run(builder, analysis_manager);
    dce.run(builder, analysis_manager);
    ce.run(builder, analysis_manager);

    {
        sdfg::passes::CommonAssignmentElimination common_assignment_elimination;
        bool applies = false;
        do {
            applies = false;
            applies |= common_assignment_elimination.run(builder, analysis_manager);
        } while (applies);
        dde.run(builder, analysis_manager);
        dce.run(builder, analysis_manager);
        ce.run(builder, analysis_manager);
        symbolic_simplification.run(builder, analysis_manager);
    }

    sdfg::passes::WhileToForConversion for_conversion_pass;
    for_conversion_pass.run(builder, analysis_manager);

    symbol_propagation_pass.run(builder, analysis_manager);

    {
        bool applies = false;
        sdfg::passes::ConditionEliminationPass condition_elimination_pass;
        do {
            applies = false;
            applies |= condition_elimination_pass.run(builder, analysis_manager);
        } while (applies);
    }

    sdfg::loops::LoopNormalFormPass loop_normalization_pass;
    loop_normalization_pass.run(builder, analysis_manager);

    symbol_propagation_pass.run(builder, analysis_manager);
    dde.run(builder, analysis_manager);
    dce.run(builder, analysis_manager);
    ce.run(builder, analysis_manager);

    memlet_combine.run(builder, analysis_manager);

    sdfg::passes::ScalarReplacement scalar_replacement_pass;
    if (scalar_replacement_pass.run(builder, analysis_manager)) {
        symbol_promotion_pass.run(builder, analysis_manager);
        symbol_propagation_pass.run(builder, analysis_manager);
        dde.run(builder, analysis_manager);
        dce.run(builder, analysis_manager);
    }

    auto code_motion = sdfg::code_motion::pipeline();
    code_motion.run(builder, analysis_manager);

    sdfg::passes::PointerEvolution pointer_evolution_pass;
    pointer_evolution_pass.run(builder, analysis_manager);
    loop_normalization_pass.run(builder, analysis_manager);

    symbol_propagation_pass.run(builder, analysis_manager);
    dce.run(builder, analysis_manager);
    dde.run(builder, analysis_manager);
    ce.run(builder, analysis_manager);

    sdfg::parallelization::AutoParallelization map_conversion_pass;
    map_conversion_pass.run(builder, analysis_manager);

    code_motion.run(builder, analysis_manager);

    dde.run(builder, analysis_manager);
    dce.run(builder, analysis_manager);
    ce.run(builder, analysis_manager);
    dataflow_simplification.run(builder, analysis_manager);

    if (target_options.use_new_fusion_in_simplify) {
        sdfg::reordering::loop_fusion::LoopFusionPass map_fusion_by_domain_pass({.allow_init_hoist = false});
        map_fusion_by_domain_pass.run(builder, analysis_manager);

        dde.run(builder, analysis_manager);
        dce.run(builder, analysis_manager);
        ce.run(builder, analysis_manager);
        sdfg::passes::Pipeline block_fusion("BlockFusion");
        block_fusion.register_pass<sdfg::passes::BlockFusionPass>();
        block_fusion.run(builder, analysis_manager);

        sdfg::passes::RedundantLoadEliminationPass rle;
        rle.run(builder, analysis_manager);
        dde.run(builder, analysis_manager);
        ce.run(builder, analysis_manager);
        sdfg::passes::TaskletFusionPass task_fuse_pass;
        task_fuse_pass.run(builder, analysis_manager);
    }

    auto map_fusion = sdfg::reordering::map_fusion(false, false);
    map_fusion.run(builder, analysis_manager);

    sdfg::fp_math::
        fuse_fmas(builder, analysis_manager, target_options, docc_context_.get_target_handler(target_options.target));

    sdfg::passes::CompileStatistics::exit_stage_if_enabled();
}

void MLIRProgram::schedule(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options) {
}

void MLIRProgram::dump(
    const sdfg::StructuredSDFG& sdfg,
    const std::filesystem::path& path,
    const std::string& type,
    bool dump_dot,
    bool dump_json
) {
    // Add metadata to SDFG
    const std::string type_suffix = type.empty() ? "" : ("." + type);
    const std::string suffixed_name = sdfg.name() + type_suffix;

    if (dump_json) {
        const std::filesystem::path sdfg_file = path / (suffixed_name + ".json");

        // Dump json
        sdfg::serializer::JSONSerializer serializer;
        const nlohmann::json j = serializer.serialize(sdfg);

        std::ofstream ofs(sdfg_file);
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open file: " + sdfg_file.string());
        }
        ofs << j.dump(2);
        ofs.close();
    }

    if (dump_dot) {
        const std::filesystem::path dot_file = path / (suffixed_name + ".dot");
        sdfg::visualizer::DotVisualizer::writeToFile(sdfg, &dot_file);
    }
}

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

std::string MLIRProgram::compile(
    sdfg::StructuredSDFG& sdfg,
    const std::filesystem::path& output_folder,
    const std::string& target,
    const std::string& instrumentation_mode,
    bool capture_args,
    bool debug_build,
    int threads,
    bool reuse_sources
) const {
    // A target with its own code generator writes its artifact in place of the C++ library.
    if (auto* handler = this->docc_context_.get_target_handler(target)) {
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
            return artifact->compile(sdfg, request);
        }
    }

    std::filesystem::path header_path = output_folder / (sdfg.name() + ".h");
    std::filesystem::path source_path = output_folder / (sdfg.name() + ".cpp");

    sdfg::builder::StructuredSDFGBuilder builder(sdfg);
    sdfg::analysis::AnalysisManager analysis_manager(sdfg, this->options_);

    // Prepare already-scheduled graphs before instrumentation and code generation.
    sdfg::passes::ReductionSharedMemoryDelinearization reduction_buffers;
    reduction_buffers.run(builder, analysis_manager);
    sdfg::passes::LanesMapPredication lanes_predication;
    lanes_predication.run(builder, analysis_manager);

    // Instrumentation plan
    std::unique_ptr<sdfg::codegen::InstrumentationPlan> instrumentation_plan;
    if (instrumentation_mode.empty()) {
        instrumentation_plan = sdfg::codegen::InstrumentationPlan::none(sdfg);
    } else if (instrumentation_mode == "ols") {
        bool sampling = this->options_.get(sdfg::codegen::INSTRUMENTATION_ADAPTIVE_SAMPLING, false);
        instrumentation_plan = sdfg::codegen::InstrumentationPlan::outermost_loops_plan(sdfg, true, sampling);
        sdfg::auto_util::add_offloading_instrumentations(*instrumentation_plan, sdfg);
    } else if (instrumentation_mode == "ols_tuned") {
        bool sampling = options_.get(sdfg::codegen::INSTRUMENTATION_ADAPTIVE_SAMPLING, false);
        instrumentation_plan =
            sdfg::codegen::InstrumentationPlan::provenance_grouped_outermost_loops_plan(sdfg, true, sampling);
        sdfg::auto_util::add_offloading_instrumentations(*instrumentation_plan, sdfg);
    } else {
        throw std::runtime_error("Unsupported instrumentation plan: " + instrumentation_mode);
    }

    // Argument capture plan
    std::unique_ptr<sdfg::codegen::ArgCapturePlan> arg_capture_plan;
    if (capture_args) {
        arg_capture_plan = sdfg::codegen::ArgCapturePlan::outermost_loops_plan(sdfg);
    } else {
        arg_capture_plan = sdfg::codegen::ArgCapturePlan::none(sdfg);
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
        .set_output_dir(output_folder)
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
#else
    compile_builder.add_link_option("-lopenblas");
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
    if (std::filesystem::path(backend_compiler_exec).filename().string().find("clang") != std::string::npos) {
        compile_builder.add_common_option("-mno-avxneconvert");
    }

    // Approximate math lets the CPU targets' loops call glibc's vector math library, whose functions err by a few ulp
    // where libm's round correctly; vectorizing calls needs them not to set errno. GPU targets use device intrinsics.
    bool cpu_target = target == "none" || target == "sequential" || target == "openmp";
    if (cpu_target && sdfg::fp_math::uses_approximate_math(sdfg)) {
        compile_builder.add_compile_option("-fno-math-errno").add_compile_option("-fveclib=libmvec");
        compile_builder.add_link_option("-lmvec");
    }
#endif

    auto fcomp_handler = compile_builder.build();
    docc::compile::CodegenBuildPool pool((threads > 0) ? threads : std::thread::hardware_concurrency());

    std::shared_ptr<sdfg::codegen::CodeSnippetFactory> snippet_factory = fcomp_handler->create_snippet_factory(sdfg);

    // Opt-in to one-shot GPU context warmup at .so load time so that the
    // first kernel invocation does not pay the cold CUDA/HIP driver+context
    // init cost. The constructor runs inside ctypes.CDLL(lib_path) during
    // `program.compile()`, i.e. before any timed user call.
    sdfg::codegen::GlobalConstructor global_constructor = sdfg::codegen::GlobalConstructor::None;
    if (target == "cuda") {
        global_constructor = sdfg::codegen::GlobalConstructor::CUDA;
    }

    sdfg::codegen::CPPCodeGenerator generator(
        sdfg,
        analysis_manager,
        *instrumentation_plan,
        *arg_capture_plan,
        snippet_factory,
        /*externals_prefix=*/"",
        global_constructor
    );

    return fcomp_handler->process(generator, pool, "lib" + sdfg.name(), reuse_sources);
}

std::unique_ptr<ExecutionEngine> MLIRProgram::
    get_execution_engine(const std::string& sdfg_name, const target::TargetOptions& target_options) {
    if (!this->has_sdfg(sdfg_name)) {
        throw std::runtime_error("Cannot find Structured SDFG: " + sdfg_name);
    }
    sdfg::StructuredSDFG& sdfg = *this->sdfgs_.at(sdfg_name);
    std::string lib_path = this->sdfg_pipe(sdfg, target_options);
    return std::make_unique<ExecutionEngine>(lib_path, sdfg);
}

std::string MLIRProgram::sdfg_pipe(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options) {
    const std::string sdfg_name = sdfg.name().substr(7);
    std::stringstream hash_input;
    hash_input << getpid() << this->mlir_str_ << this->options_.hash() << target_options.target
               << target_options.category << target_options.remote_tuning << target_options.use_new_fusion_in_simplify;
    if (target_options.fuse_fma.has_value()) {
        hash_input << *target_options.fuse_fma;
    }
    hash_input << target_options.contraction_precision;
    if (target_options.options) {
        hash_input << target_options.options->hash();
    }
    const size_t stable_id = std::hash<std::string>{}(hash_input.str());
    std::ostringstream hex_stream;
    hex_stream << std::hex << stable_id;
    const std::string stable_str = hex_stream.str();
    const std::filesystem::path output_folder = this->base_folder_ / (sdfg_name + "-" + stable_str);
    std::filesystem::create_directories(output_folder);

    this->dump(sdfg, output_folder, "mlir0.parsed", true, true);
    sdfg.validate();
    this->einsum(sdfg);
    this->dump(sdfg, output_folder, "mlir1.einsum", true, true);
    this->expand(sdfg, target_options);
    this->dump(sdfg, output_folder, "mlir2.expanded", true, true);
    this->simplify(sdfg, target_options);
    this->dump(sdfg, output_folder, "mlir3.opt", true, true);
    this->schedule(sdfg, target_options);
    this->dump(sdfg, output_folder, "mlir5.post_shed", true, true);

    return this->compile(sdfg, output_folder, target_options.target);
}

MLIRProgram::MLIRProgram(sdfg::plugins::Context& context, const std::string& mlir_str, const sdfg::Options& options)
    : docc_context_(context), mlir_str_(mlir_str), options_(options) {
    char* docc_tmp_env = std::getenv("DOCC_TMP");
    if (!docc_tmp_env) {
        std::filesystem::path tmp;
        char* tmpdir_env = std::getenv("TMPDIR");
        if (!tmpdir_env) {
            tmp = std::filesystem::path("/tmp");
        } else {
            tmp = std::filesystem::path(tmpdir_env);
        }
        char* user_name_env = std::getenv("USER");
        if (!user_name_env) {
            this->base_folder_ = tmp / "DOCC";
        } else {
            this->base_folder_ = tmp / user_name_env / "DOCC";
        }
    } else {
        this->base_folder_ = std::filesystem::path(docc_tmp_env);
    }
    std::filesystem::create_directories(this->base_folder_);
}

MLIRProgram::MLIRProgram(sdfg::plugins::Context& context, const ::mlir::ModuleOp& module_op, const sdfg::Options& options)
    : MLIRProgram(context, lifting::ModuleToSDFG::module_op_to_str(module_op), options) {
}

void MLIRProgram::to_sdfgs() {
    lifting::ModuleToSDFG lifting(this->mlir_str_);
    auto results = lifting.run();
    for (long long i = 0, e = results.size(); i < e; i++) {
        this->sdfgs_.insert({results[i]->name(), std::move(results[i])});
    }
}

std::string MLIRProgram::sdfg_pipe(const std::string& sdfg_name, const target::TargetOptions& target_options) {
    if (!this->has_sdfg(sdfg_name)) {
        throw std::runtime_error("Cannot find Structured SDFG: " + sdfg_name);
    }
    return this->sdfg_pipe(*this->sdfgs_.at(sdfg_name), target_options);
}

bool MLIRProgram::has_sdfg(const std::string& sdfg_name) {
    if (!this->sdfgs_converted_) {
        this->to_sdfgs();
        this->sdfgs_converted_ = true;
    }
    return this->sdfgs_.contains(sdfg_name);
}

const sdfg::StructuredSDFG& MLIRProgram::get_sdfg(const std::string& sdfg_name) {
    if (!this->has_sdfg(sdfg_name)) {
        throw std::runtime_error("Cannot find Structured SDFG: " + sdfg_name);
    }
    return *this->sdfgs_.at(sdfg_name);
}

} // namespace mlir
} // namespace docc
