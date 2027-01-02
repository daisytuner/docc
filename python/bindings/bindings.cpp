#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cstring>
#include <filesystem>
#include <fstream>

#include "analysis/py_analysis.h"
#include "builder/py_structured_sdfg_builder.h"
#include "control_flow/py_control_flow.h"
#include "cutouts/py_cutout.h"
#include "data_flow/py_cmath.h"
#include "data_flow/py_code_node.h"
#include "data_flow/py_data_flow_graph.h"
#include "data_flow/py_data_flow_node.h"
#include "data_flow/py_memlet.h"
#include "data_flow/py_tasklet.h"
#include "metrics/py_metrics.h"
#include "passes/py_passes.h"
#include "py_structured_sdfg.h"
#include "sdfg/data_flow/data_flow_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/passes/rpc/daisytuner_rpc_context.h"
#include "sdfg/passes/rpc/rpc_context.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/symbolic/extreme_values.h"
#include "sdfg/symbolic/options.h"
#include "targets/py_gpu_arch.h"
#include "transformations/py_replayer.h"
#include "transformations/py_transformations.h"
#include "types/py_types.h"

#include <sdfg/data_flow/tasklet.h>
#include <sdfg/element.h>
#include <sdfg/passes/rpc/rpc_context.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/types/structure.h>
#include <sdfg/types/type.h>

#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/codegen/instrumentation/instrumentation_plan.h>
#include <sdfg/fp_math/passes/contraction_precision.h>
#include <sdfg/opt/plugin.h>
#include <sdfg/passes/expansion/library_node_expansion_pass.h>
#include <sdfg/plugins/plugins.h>
#include <sdfg/serializer/json_serializer.h>
#include <sdfg/tiles/analysis/reduction_buffer_analysis.h>

#include <sdfg/passes/statistics.h>

#include "docc/target/docc_target.h"
#include "docc/target/omp/target.h"
#include "docc/util/docc_paths.h"

#ifdef DOCC_HAS_TARGET_ET
#include <docc/target/et/target.h>
#endif
#include <docc/target/tenstorrent/target.h>
#ifdef DOCC_HAS_TARGET_AXELERA
#include <docc/target/axelera/target.h>
#include "targets/py_axelera.h"
#endif
#include "boost/stacktrace/stacktrace.hpp"

namespace py = pybind11;
using namespace sdfg::types;

namespace sdfg {
namespace passes {
void register_core_passes(plugins::Context& context) {
    LibraryNodeExpansionPass pass;
    for (const auto& spec : pass.options()) {
        context.option_registry().register_option(spec);
    }
    // Shared option consumed by BoundAnalysis across many analyses/passes.
    context.option_registry().register_option(
        symbolic::BOUND_BUDGET
            .spec(symbolic::DEFAULT_BOUND_BUDGET, "Proof-search work budget for symbolic bound analysis")
    );
    // Opt-in adaptive sampling: wrap each instrumented region in a loop that
    // repeats the measurement until its runtime confidence interval converges.
    context.option_registry().register_option(
        codegen::INSTRUMENTATION_ADAPTIVE_SAMPLING
            .spec(false, "Wrap instrumented regions in an adaptive (CI-based) sampling loop")
    );
    context.option_registry().register_option(
        tiles::ReductionBufferAnalysis::FLOAT_ACCUMULATION
            .spec(false, "Accumulate Half and BFloat reduction partials in Float")
    );
}
} // namespace passes
} // namespace sdfg

PYBIND11_MODULE(_sdfg, m) {
    m.doc() = "A JIT compiler for Numpy-based Python programs targeting various hardware backends.";

    static sdfg::plugins::Context docc_context = sdfg::plugins::Context::global_context();
    sdfg::codegen::register_default_dispatchers();
    sdfg::serializer::register_default_serializers();
    sdfg::passes::register_core_passes(docc_context);
    sdfg::register_opt_plugins(docc_context);
    docc::target::register_builtin_targets(docc_context);
    docc::target::omp::register_plugin(docc_context);
#ifdef DOCC_HAS_TARGET_ET
    docc::target::et::register_plugin(docc_context);
#endif
    docc::target::tenstorrent::register_plugin(docc_context);
#ifdef DOCC_HAS_TARGET_AXELERA
    docc::target::axelera::register_plugin(docc_context);
#endif

    // Discovery: enumerate registered options so the frontend (DoccOptions)
    // can accept and validate them without hardcoding each one.
    m.def(
        "registered_options",
        [&]() {
            py::list out;
            for (const auto& [key, spec] : docc_context.option_registry().options()) {
                py::dict d;
                d["key"] = spec.key;
                const char* type_name = "string";
                switch (spec.type) {
                    case sdfg::OptionType::Bool:
                        type_name = "bool";
                        break;
                    case sdfg::OptionType::Int:
                        type_name = "int";
                        break;
                    case sdfg::OptionType::Double:
                        type_name = "double";
                        break;
                    case sdfg::OptionType::String:
                        type_name = "string";
                        break;
                }
                d["type"] = type_name;
                std::visit(
                    [&](auto&& v) {
                        d["default"] = py::cast(v);
                    },
                    spec.default_value
                );
                d["doc"] = spec.doc;
                out.append(d);
            }
            return out;
        },
        "List registered options (dicts with key, type, default, doc)"
    );

    // last handler, to dump stacktraces of uncaught exceptions
    py::register_local_exception_translator([](std::exception_ptr p) {
        try {
            if (p) {
                std::rethrow_exception(p);
            }
        } catch (const std::exception& e) {
            auto c = std::current_exception();
            boost::stacktrace::stacktrace trace = boost::stacktrace::stacktrace::from_current_exception();
            std::cerr << "Uncaught exception: '" << e.what() << "'";
            if (!trace.empty()) {
                std::cerr << ", trace:\n" << trace;
            }
            std::cerr << std::endl;

            throw;
        }
    });

    register_types(m);

    // Classes referenced by signatures in the bindings below must be registered before them,
    // otherwise pybind11 writes their C++ names into the docstrings.
    py::class_<sdfg::DebugInfo>(m, "DebugInfo")
        .def(py::init<>())
        .def(
            py::init<std::string, size_t, size_t, size_t, size_t>(),
            py::arg("filename"),
            py::arg("start_line"),
            py::arg("start_column"),
            py::arg("end_line"),
            py::arg("end_column")
        )
        .def(
            py::init<std::string, std::string, size_t, size_t, size_t, size_t>(),
            py::arg("filename"),
            py::arg("function"),
            py::arg("start_line"),
            py::arg("start_column"),
            py::arg("end_line"),
            py::arg("end_column")
        )
        .def_property_readonly("filename", &sdfg::DebugInfo::filename)
        .def_property_readonly("function", &sdfg::DebugInfo::function)
        .def_property_readonly("start_line", &sdfg::DebugInfo::start_line)
        .def_property_readonly("start_column", &sdfg::DebugInfo::start_column)
        .def_property_readonly("end_line", &sdfg::DebugInfo::end_line)
        .def_property_readonly("end_column", &sdfg::DebugInfo::end_column)
        // A Python expression, as stub generators print the default arguments of the builder's functions.
        .def("__repr__", [](const sdfg::DebugInfo& self) {
            if (self.filename().empty() && self.function().empty() && self.start_line() == 0 &&
                self.start_column() == 0 && self.end_line() == 0 && self.end_column() == 0) {
                return std::string("DebugInfo()");
            }
            return "DebugInfo(" + py::repr(py::str(self.filename())).cast<std::string>() + ", " +
                   py::repr(py::str(self.function())).cast<std::string>() + ", " + std::to_string(self.start_line()) +
                   ", " + std::to_string(self.start_column()) + ", " + std::to_string(self.end_line()) + ", " +
                   std::to_string(self.end_column()) + ")";
        });

    py::class_<sdfg::Options>(m, "Options")
        .def("has", &sdfg::Options::has, py::arg("key"), "Check whether a value is set for the given option")
        .def(
            "set",
            &sdfg::Options::set,
            py::arg("key"),
            py::arg("value"),
            "Set a raw option value without registry validation"
        )
        .def(
            "set_option",
            [&](sdfg::Options& self, const std::string& key, sdfg::OptionValue value) {
                self.set_option(docc_context.option_registry(), key, value);
            },
            py::arg("key"),
            py::arg("value"),
            "Validate the key against the option registry and set a type-coerced value"
        )
        .def_property_readonly(
            "_ptr",
            [](sdfg::Options& self) {
                return reinterpret_cast<uintptr_t>(&self);
            },
            "Get native pointer to Options for external plugin use"
        );

    py::class_<docc::target::TargetOptions>(m, "TargetOptions")
        .def(py::init<>())
        .def(
            py::init<std::string, std::string, bool>(),
            py::arg("target"),
            py::arg("category"),
            py::arg("remote_tuning") = false
        )
        .def_readwrite<>("target", &docc::target::TargetOptions::target)
        .def_readwrite<>("category", &docc::target::TargetOptions::category)
        .def_readwrite<>("remote_tuning", &docc::target::TargetOptions::remote_tuning)
        .def_readwrite<>("use_new_fusion_in_simplify", &docc::target::TargetOptions::use_new_fusion_in_simplify)
        .def_readwrite<>("fuse_fma", &docc::target::TargetOptions::fuse_fma)
        .def_readwrite<>("reciprocal_math", &docc::target::TargetOptions::reciprocal_math)
        .def_readwrite<>("contraction_precision", &docc::target::TargetOptions::contraction_precision)
        .def_readwrite<>("options", &docc::target::TargetOptions::options);

    register_gpu_arch(m, docc_context);
#ifdef DOCC_HAS_TARGET_AXELERA
    register_axelera(m);
#endif
    register_data_flow_node(m);
    register_tasklet(m);
    register_code_node(m);
    register_memlet(m);
    register_data_flow_graph(m);
    register_control_flow(m);
    register_gpu_arch_schedule_lookup(m);
    register_cmath(m);
    register_analysis(m);
    register_replayer(m);
    register_transformations(m);
    register_passes(m, docc_context);
    register_cutout(m);
    register_metrics(m);

    py::class_<sdfg::passes::rpc::RpcContext>(m, "RpcContext");

    py::class_<sdfg::passes::rpc::SimpleRpcContext, sdfg::passes::rpc::RpcContext>(m, "SimpleRpcContext")
        .def(
            py::init<std::string, std::string, std::unordered_map<std::string, std::string>>(),
            py::arg("host"),
            py::arg("endpoint"),
            py::arg("headers")
        )
        .def_static(
            "build_from_file",
            &sdfg::passes::rpc::build_rpc_context_from_file,
            py::arg("path"),
            "Read Server Context from JSON file"
        )
        .def_static(
            "build_from_env",
            []() {
                sdfg::passes::rpc::SimpleRpcContextBuilder b;
                return b.from_env().build();
            },
            "Read from the file pointed to by $SDFG_RPC_CONFIG"
        )
        .def_static(
            "build_auto",
            &sdfg::passes::rpc::build_rpc_context_auto,
            "Use whatever config you can find to build a context. Default to local server"
        )
        .def_static(
            "build_local", &sdfg::passes::rpc::build_rpc_context_local, "Use localhost:8080/docc as in example server"
        );


    py::class_<sdfg::passes::rpc::DaisytunerRpcContext, sdfg::passes::rpc::SimpleRpcContext>(m, "DaisytunerRpcContext")
        .def(py::init<std::string, bool>(), py::arg("license_token"), py::arg("is_job_token") = false)
        .def_static(
            "from_docc_config",
            sdfg::passes::rpc::DaisytunerRpcContext::from_docc_config,
            "Read license config from an already setup DOCC"
        );

    // Register SDFG class
    py::class_<PyStructuredSDFG>(m, "StructuredSDFG")
        .def_static(
            "from_file",
            [&](const std::string& file_path) {
                return PyStructuredSDFG::from_file(docc_context, file_path);
            },
            py::arg("file_path"),
            "Load a StructuredSDFG from file"
        )
        .def_static(
            "parse",
            [&](const std::string& sdfg_text) {
                return PyStructuredSDFG::parse(docc_context, sdfg_text);
            },
            py::arg("sdfg_text"),
            "Parse a StructuredSDFG from text"
        )
        .def_property_readonly("name", &PyStructuredSDFG::name)
        .def(
            "set_option",
            &PyStructuredSDFG::set_option,
            py::arg("key"),
            py::arg("value"),
            "Override a registered option for this SDFG"
        )
        .def_property_readonly(
            "options",
            [](PyStructuredSDFG& self) -> sdfg::Options& {
                return self.options();
            },
            py::return_value_policy::reference_internal,
            "Access the option bag owned by this SDFG"
        )
        .def_property_readonly(
            "_ptr",
            [](PyStructuredSDFG& self) {
                return reinterpret_cast<uintptr_t>(&self.sdfg());
            },
            "Get native pointer to StructuredSDFG for external plugin use"
        )
        .def_property_readonly(
            "_context_ptr",
            [](PyStructuredSDFG& self) {
                return reinterpret_cast<uintptr_t>(&self.docc_context());
            },
            "Get native pointer to the SDFG's plugin context"
        )
        .def_property_readonly(
            "_options_ptr",
            [](PyStructuredSDFG& self) {
                return reinterpret_cast<uintptr_t>(&self.options());
            },
            "Get native pointer to the SDFG's sdfg::Options for external plugin use"
        )
        .def_property_readonly(
            "root",
            [](PyStructuredSDFG& self) -> sdfg::structured_control_flow::Sequence& {
                return self.root();
            },
            py::return_value_policy::reference,
            "Get the root sequence of the SDFG"
        )
        .def_property_readonly("return_type", &PyStructuredSDFG::return_type, py::return_value_policy::reference)
        .def("declaration", &PyStructuredSDFG::declaration, py::arg("name"))
        .def("kind", &PyStructuredSDFG::kind, py::arg("name"))
        .def("storage_type", &PyStructuredSDFG::storage_type, py::arg("name"))
        .def("value_type", &PyStructuredSDFG::value_type, py::arg("name"), py::return_value_policy::reference_internal)
        .def("exists", &PyStructuredSDFG::exists, py::arg("name"))
        .def("is_argument", &PyStructuredSDFG::is_argument, py::arg("name"))
        .def("is_transient", &PyStructuredSDFG::is_transient, py::arg("name"))
        .def_property_readonly("arguments", &PyStructuredSDFG::arguments)
        .def_property_readonly("containers", &PyStructuredSDFG::containers)
        .def("validate", &PyStructuredSDFG::validate, "Validates the SDFG")
        .def("einsum", &PyStructuredSDFG::einsum, "Performs Einsum detection")
        .def(
            "approximate_math",
            &PyStructuredSDFG::approximate_math,
            "Marks all CMath nodes approximate, allowing fast device intrinsics (e.g. __expf)"
        )
        .def(
            "widen_floats",
            &PyStructuredSDFG::widen_floats,
            py::arg("types"),
            "Widens the given float types to Float, as expansion does for the types a target does not store"
        )
        .def(
            "expand",
            static_cast<void (PyStructuredSDFG::*)()>(&PyStructuredSDFG::expand),
            "Expand step w/o target support for backwards compatibility"
        )
        .def(
            "expand",
            static_cast<void (PyStructuredSDFG::*)(const std::string&, const std::string&)>(&PyStructuredSDFG::expand),
            "Expand step"
        )
        .def(
            "expand",
            static_cast<void (PyStructuredSDFG::*)(const docc::target::TargetOptions&)>(&PyStructuredSDFG::expand),
            py::arg("options"),
            "Expand step"
        )
        .def(
            "simplify",
            &PyStructuredSDFG::simplify,
            py::arg_v("options", docc::target::TargetOptions{}, "TargetOptions()"),
            "Simplify the SDFG"
        )
        .def(
            "dump",
            &PyStructuredSDFG::dump,
            py::arg("path"),
            py::arg("type") = "",
            py::arg("dump_dot") = false,
            py::arg("dump_json") = true,
            py::arg("record_for_instrumentation") = false
        )
        .def(
            "schedule",
            static_cast<
                void (PyStructuredSDFG::*)(const std::string&, const std::string&, bool)>(&PyStructuredSDFG::schedule),
            py::arg("target"),
            py::arg("category"),
            py::arg("remote_tuning") = false,
            "Schedule the SDFG"
        )
        .def(
            "schedule",
            static_cast<
                void (PyStructuredSDFG::*)(const docc::target::TargetOptions&, bool, bool)>(&PyStructuredSDFG::schedule),
            py::arg("options"),
            py::arg("schedule_loops") = true,
            py::arg("normalize") = true,
            "Schedule the SDFG. With normalize=False, it is scheduled as it is instead of in the target's normal form."
        )
        .def(
            "promote_device_residency",
            &PyStructuredSDFG::promote_device_residency,
            py::arg("is_rocm"),
            "Run the device-resident argument promotion pass; returns true if the SDFG was promoted"
        )
        .def(
            "_compile",
            &PyStructuredSDFG::compile,
            py::arg("output_folder"),
            py::arg("target"),
            py::arg("instrumentation_mode") = "",
            py::arg("capture_args") = false,
            py::arg("debug_build") = false,
            py::arg("threads") = 0, // means hardware-threads
            py::arg("reuse_sources") = false
        )
        .def("metadata", &PyStructuredSDFG::metadata, py::arg("key"), "Get metadata value")
        .def("add_metadata", &PyStructuredSDFG::add_metadata, py::arg("key"), py::arg("value"), "Set metadata value")
        .def_property(
            "output_dir",
            [](PyStructuredSDFG* self) {
                return self->metadata("output_dir");
            },
            [](PyStructuredSDFG* self, const std::string& path) {
                self->set_output_dir(path);
            },
            "Get or set the output directory metadata"
        )
        .def("loop_report", &PyStructuredSDFG::loop_report, "Get loop statistics from the SDFG")
        .def("to_json", &PyStructuredSDFG::to_json, "Serialize the SDFG to a JSON string")
        .def("to_dot", &PyStructuredSDFG::to_dot, "Serialize the SDFG to a DOT graph string")
        .def("to_cpp", &PyStructuredSDFG::to_cpp, "Generate C++ code from the SDFG");

    // Register StructuredSDFGBuilder class
    py::class_<PyStructuredSDFGBuilder>(m, "StructuredSDFGBuilder")
        .def(
            py::init([](const std::string& name) {
                return std::make_unique<PyStructuredSDFGBuilder>(docc_context, name);
            }),
            py::arg("name"),
            "Create a StructuredSDFGBuilder with the given name"
        )
        .def(
            py::init([](const std::string& name, const IType& return_type) {
                return std::make_unique<PyStructuredSDFGBuilder>(docc_context, name, return_type);
            }),
            py::arg("name"),
            py::arg("return_type"),
            "Create a StructuredSDFGBuilder with the given name and return type"
        )
        .def(py::init<PyStructuredSDFG&>(), py::arg("sdfg"), "Create a StructuredSDFGBuilder to modify an existing SDFG")
        .def("move", &PyStructuredSDFGBuilder::move, "Move the built StructuredSDFG and return it")
        .def(
            "dump",
            [](PyStructuredSDFGBuilder& self,
               const std::filesystem::path& output_dir,
               const std::string& type,
               bool dump_json,
               bool dump_dot) {
                // Accept a str or os.PathLike from Python (converted to
                // std::filesystem::path by pybind11) and forward it as a string
                // to the underlying dump implementation.
                self.dump(output_dir.string(), type, dump_json, dump_dot);
            },
            py::arg("output_dir"),
            py::arg("type"),
            py::arg("dump_json") = true,
            py::arg("dump_dot") = true,
            "Dump the SDFG to the given directory (accepts a str or os.PathLike path)"
        )
        .def(
            "add_metadata",
            &PyStructuredSDFGBuilder::add_metadata,
            py::arg("key"),
            py::arg("value"),
            "Add metadata to the SDFG"
        )
        .def(
            "remove_metadata", &PyStructuredSDFGBuilder::remove_metadata, py::arg("key"), "Remove metadata from the SDFG"
        )
        .def(
            "has_metadata",
            &PyStructuredSDFGBuilder::has_metadata,
            py::arg("key"),
            "True iff the key exists in the metadata of the SDFG"
        )
        .def(
            "get_metadata",
            &PyStructuredSDFGBuilder::get_metadata,
            py::arg("key"),
            "Gets the metadata value corresponding to the provided key in the SDFG"
        )
        .def("metadata", &PyStructuredSDFGBuilder::metadata, "Returns all the metadata")
        .def(
            "add_container",
            &PyStructuredSDFGBuilder::add_container,
            py::arg("name"),
            py::arg("type"),
            py::arg("is_argument") = false,
            "Add a container to the SDFG"
        )
        .def("exists", &PyStructuredSDFGBuilder::exists, py::arg("name"), "Check if a container exists in the SDFG")
        .def(
            "set_return_type",
            &PyStructuredSDFGBuilder::set_return_type,
            py::arg("type"),
            "Set the return type of the SDFG"
        )
        .def(
            "find_new_name",
            &PyStructuredSDFGBuilder::find_new_name,
            py::arg("prefix") = "tmp_",
            "Find a new unique name in the SDFG with the given prefix"
        )
        .def(
            "add_assumption_lb",
            &PyStructuredSDFGBuilder::add_assumption_lb,
            py::arg("symbol"),
            py::arg("bound"),
            "Add a lower bound assumption for a symbolic variable"
        )
        .def(
            "add_assumption_ub",
            &PyStructuredSDFGBuilder::add_assumption_ub,
            py::arg("symbol"),
            py::arg("bound"),
            "Add an upper bound assumption for a symbolic variable"
        )
        .def(
            "add_assumption_const",
            &PyStructuredSDFGBuilder::add_assumption_const,
            py::arg("symbol"),
            py::arg("constant"),
            "Add a constancy assumption for a symbolic variable"
        )
        .def(
            "add_return",
            &PyStructuredSDFGBuilder::add_return,
            py::arg("data"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            "Add a return statement to the SDFG"
        )
        .def(
            "add_constant_return",
            &PyStructuredSDFGBuilder::add_constant_return,
            py::arg("value"),
            py::arg("type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            "Add a constant return statement to the SDFG"
        )
        .def(
            "add_assignment",
            &PyStructuredSDFGBuilder::add_assignment,
            py::arg("target"),
            py::arg("value"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            "Add an assignment to the SDFG"
        )
        .def(
            "begin_if",
            &PyStructuredSDFGBuilder::begin_if,
            py::arg("condition"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def("begin_else", &PyStructuredSDFGBuilder::begin_else, py::arg("debug_info") = sdfg::DebugInfo())
        .def("end_if", &PyStructuredSDFGBuilder::end_if)
        .def(
            "begin_while",
            &PyStructuredSDFGBuilder::begin_while,
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def("add_break", &PyStructuredSDFGBuilder::add_break, py::arg("debug_info") = sdfg::DebugInfo())
        .def("add_continue", &PyStructuredSDFGBuilder::add_continue, py::arg("debug_info") = sdfg::DebugInfo())
        .def("end_while", &PyStructuredSDFGBuilder::end_while)
        .def(
            "begin_for",
            &PyStructuredSDFGBuilder::begin_for,
            py::arg("var"),
            py::arg("start"),
            py::arg("end"),
            py::arg("step"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def("end_for", &PyStructuredSDFGBuilder::end_for)
        .def(
            "begin_map",
            &PyStructuredSDFGBuilder::begin_map,
            py::arg("var"),
            py::arg("start"),
            py::arg("end"),
            py::arg("step"),
            py::arg("schedule_type") = nullptr,
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def("end_map", &PyStructuredSDFGBuilder::end_map)
        .def(
            "begin_reduce",
            &PyStructuredSDFGBuilder::begin_reduce,
            py::arg("var"),
            py::arg("start"),
            py::arg("end"),
            py::arg("step"),
            py::arg("reductions"),
            py::arg("schedule_type") = nullptr,
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def("end_reduce", &PyStructuredSDFGBuilder::end_reduce)
        .def(
            "set_loop_condition",
            [](PyStructuredSDFGBuilder& builder,
               sdfg::structured_control_flow::StructuredLoop& loop,
               const std::string& condition) {
                auto parsed = sdfg::symbolic::parse(condition);
                auto boolean = SymEngine::rcp_dynamic_cast<const SymEngine::Boolean>(parsed);
                if (boolean.is_null()) {
                    throw std::invalid_argument("Loop condition must be a boolean expression");
                }
                builder.builder().update_loop(loop, loop.indvar(), boolean, loop.init(), loop.update());
            },
            py::arg("loop"),
            py::arg("condition"),
            "Set a loop's boolean condition without changing its iteration variable, start or step"
        )
        .def(
            "add_assignments",
            &PyStructuredSDFGBuilder::add_assignments,
            py::arg("lhs"),
            py::arg("rhs"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_empty_assignments",
            &PyStructuredSDFGBuilder::add_empty_assignments,
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_gemm",
            &PyStructuredSDFGBuilder::add_gemm,
            py::arg("A"),
            py::arg("B"),
            py::arg("C"),
            py::arg("alpha"),
            py::arg("beta"),
            py::arg("m"),
            py::arg("n"),
            py::arg("k"),
            py::arg("trans_a") = false,
            py::arg("trans_b") = false,
            py::arg("a_subset") = std::vector<std::string>(),
            py::arg("b_subset") = std::vector<std::string>(),
            py::arg("c_subset") = std::vector<std::string>(),
            py::arg("lda") = "",
            py::arg("ldb") = "",
            py::arg("ldc") = "",
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_dot",
            &PyStructuredSDFGBuilder::add_dot,
            py::arg("X"),
            py::arg("Y"),
            py::arg("result"),
            py::arg("n"),
            py::arg("incx"),
            py::arg("incy"),
            py::arg("x_subset") = std::vector<std::string>(),
            py::arg("y_subset") = std::vector<std::string>(),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_elementwise_op",
            &PyStructuredSDFGBuilder::add_elementwise_op,
            py::arg("op_type"),
            py::arg("A"),
            py::arg("A_type"),
            py::arg("B"),
            py::arg("B_type"),
            py::arg("C"),
            py::arg("C_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_elementwise_tasklet_op",
            &PyStructuredSDFGBuilder::add_elementwise_tasklet_op,
            py::arg("tasklet_code"),
            py::arg("inputs"),
            py::arg("input_types"),
            py::arg("output"),
            py::arg("output_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_elementwise_cmath_op",
            &PyStructuredSDFGBuilder::add_elementwise_cmath_op,
            py::arg("func"),
            py::arg("A"),
            py::arg("A_type"),
            py::arg("B"),
            py::arg("B_type"),
            py::arg("C"),
            py::arg("C_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_elementwise_unary_op",
            &PyStructuredSDFGBuilder::add_elementwise_unary_op,
            py::arg("op_type"),
            py::arg("A"),
            py::arg("A_type"),
            py::arg("C"),
            py::arg("C_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_elementwise_unary_cmath_op",
            &PyStructuredSDFGBuilder::add_elementwise_unary_cmath_op,
            py::arg("func"),
            py::arg("A"),
            py::arg("A_type"),
            py::arg("C"),
            py::arg("C_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_relu",
            &PyStructuredSDFGBuilder::add_relu,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_gelu",
            &PyStructuredSDFGBuilder::add_gelu,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("tanh_approx") = false,
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_elu",
            &PyStructuredSDFGBuilder::add_elu,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Alpha"),
            py::arg("Alpha_type"),
            py::arg("Scale"),
            py::arg("Scale_type"),
            py::arg("InputScale"),
            py::arg("InputScale_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_erf",
            &PyStructuredSDFGBuilder::add_erf,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_leaky_relu",
            &PyStructuredSDFGBuilder::add_leaky_relu,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Alpha"),
            py::arg("Alpha_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_clamp",
            &PyStructuredSDFGBuilder::add_clamp,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Min"),
            py::arg("Min_type"),
            py::arg("Max"),
            py::arg("Max_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_conv",
            &PyStructuredSDFGBuilder::add_conv,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("W"),
            py::arg("W_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("shape"),
            py::arg("kernel_shape"),
            py::arg("strides"),
            py::arg("pads"),
            py::arg("dilations"),
            py::arg("output_channels"),
            py::arg("group"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_conv_with_bias",
            &PyStructuredSDFGBuilder::add_conv_with_bias,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("W"),
            py::arg("W_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("B"),
            py::arg("B_type"),
            py::arg("shape"),
            py::arg("kernel_shape"),
            py::arg("strides"),
            py::arg("pads"),
            py::arg("dilations"),
            py::arg("output_channels"),
            py::arg("group"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_batchnorm_with_bias",
            &PyStructuredSDFGBuilder::add_batchnorm_with_bias,
            py::arg("Batch"),
            py::arg("Batch_type"),
            py::arg("Var"),
            py::arg("Var_type"),
            py::arg("E"),
            py::arg("E_type"),
            py::arg("Gamma"),
            py::arg("Gamma_type"),
            py::arg("Beta"),
            py::arg("Beta_type"),
            py::arg("epsilon"),
            py::arg("epsilon_type"),
            py::arg("B_out"),
            py::arg("B_out_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_layernorm",
            &PyStructuredSDFGBuilder::add_layernorm,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Eps"),
            py::arg("Eps_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("Mean"),
            py::arg("Mean_type"),
            py::arg("Rstd"),
            py::arg("Rstd_type"),
            py::arg("normalized_shape"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_layernorm_affine",
            &PyStructuredSDFGBuilder::add_layernorm_affine,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Eps"),
            py::arg("Eps_type"),
            py::arg("Gamma"),
            py::arg("Gamma_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("Mean"),
            py::arg("Mean_type"),
            py::arg("Rstd"),
            py::arg("Rstd_type"),
            py::arg("normalized_shape"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_layernorm_affine_with_bias",
            &PyStructuredSDFGBuilder::add_layernorm_affine_with_bias,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Eps"),
            py::arg("Eps_type"),
            py::arg("Gamma"),
            py::arg("Gamma_type"),
            py::arg("Beta"),
            py::arg("Beta_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("Mean"),
            py::arg("Mean_type"),
            py::arg("Rstd"),
            py::arg("Rstd_type"),
            py::arg("normalized_shape"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_pooling",
            &PyStructuredSDFGBuilder::add_pooling,
            py::arg("mode_type"),
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("shape"),
            py::arg("kernel_shape"),
            py::arg("strides"),
            py::arg("pads"),
            py::arg("dilations"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_upsample_bilinear2d",
            &PyStructuredSDFGBuilder::add_upsample_bilinear2d,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("input_shape"),
            py::arg("output_shape"),
            py::arg("align_corners"),
            py::arg("scale_factors"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_cast_op",
            &PyStructuredSDFGBuilder::add_cast_op,
            py::arg("A"),
            py::arg("A_type"),
            py::arg("C"),
            py::arg("C_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_copy_op",
            &PyStructuredSDFGBuilder::add_copy_op,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_conditional_copy_op",
            &PyStructuredSDFGBuilder::add_conditional_copy_op,
            py::arg("Mask"),
            py::arg("Mask_type"),
            py::arg("X1"),
            py::arg("X1_type"),
            py::arg("X2"),
            py::arg("X2_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_concat_op",
            &PyStructuredSDFGBuilder::add_concat_op,
            py::arg("tensors"),
            py::arg("tensor_types"),
            py::arg("result"),
            py::arg("result_type"),
            py::arg("dim"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_const_padding_op",
            &PyStructuredSDFGBuilder::add_const_padding_op,
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Val"),
            py::arg("Val_type"),
            py::arg("pads"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_embedding_op",
            &PyStructuredSDFGBuilder::add_embedding_op,
            py::arg("W"),
            py::arg("W_type"),
            py::arg("I"),
            py::arg("I_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_embedding_renorm_op",
            &PyStructuredSDFGBuilder::add_embedding_renorm_op,
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("Weight"),
            py::arg("Weight_type"),
            py::arg("Indices"),
            py::arg("Indices_type"),
            py::arg("MaxNorm"),
            py::arg("MaxNorm_type"),
            py::arg("NormType"),
            py::arg("NormType_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_index_op",
            &PyStructuredSDFGBuilder::add_index_op,
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Indices"),
            py::arg("Index_types"),
            py::arg("index_positions"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_reduce_op",
            &PyStructuredSDFGBuilder::add_reduce_op,
            py::arg("op_type"),
            py::arg("input"),
            py::arg("input_type"),
            py::arg("output"),
            py::arg("output_type"),
            py::arg("axes"),
            py::arg("keepdims"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_broadcast_op",
            &PyStructuredSDFGBuilder::add_broadcast_op,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("input_shape"),
            py::arg("output_shape"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_matmul_op",
            &PyStructuredSDFGBuilder::add_matmul_op,
            py::arg("A"),
            py::arg("A_type"),
            py::arg("B"),
            py::arg("B_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_ozaki_matmul_op",
            &PyStructuredSDFGBuilder::add_ozaki_matmul_op,
            py::arg("A"),
            py::arg("A_type"),
            py::arg("scales"),
            py::arg("scales_type"),
            py::arg("slices"),
            py::arg("slice_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_ozaki_slice_op",
            &PyStructuredSDFGBuilder::add_ozaki_slice_op,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("scales"),
            py::arg("scales_type"),
            py::arg("slices"),
            py::arg("slice_type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_tile_copy_node",
            &PyStructuredSDFGBuilder::add_tile_copy_node,
            py::arg("buffer_name"),
            py::arg("global_name"),
            py::arg("global_layout"),
            py::arg("buffer_layout"),
            py::arg("pointer_type"),
            py::arg("direction") = "in",
            py::arg("implementation") = "",
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference,
            "Add a whole-block cooperative TileCopyNode staging one tile between a "
            "global container and a local (shared/LDS) buffer; direction 'in' "
            "(global->buffer) or 'out'."
        )
        .def(
            "add_fill_op",
            &PyStructuredSDFGBuilder::add_fill_op,
            py::arg("X"),
            py::arg("X_type"),
            py::arg("Y"),
            py::arg("Y_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_arange",
            &PyStructuredSDFGBuilder::add_arange,
            py::arg("start"),
            py::arg("start_type"),
            py::arg("end"),
            py::arg("end_type"),
            py::arg("step"),
            py::arg("step_type"),
            py::arg("out"),
            py::arg("out_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_einsum",
            [](PyStructuredSDFGBuilder& self,
               const std::vector<std::string>& inputs,
               const std::string& output,
               const std::vector<std::tuple<std::string, std::string, std::string>>& dims,
               const std::vector<std::string>& out_indices,
               const std::vector<std::vector<std::string>>& in_indices,
               py::list input_types,
               const sdfg::types::Tensor& output_type,
               const sdfg::DebugInfo& debug_info) {
                std::vector<const sdfg::types::Tensor*> types;
                for (auto item : input_types) {
                    types.push_back(&item.cast<const sdfg::types::Tensor&>());
                }
                self.add_einsum(inputs, output, dims, out_indices, in_indices, types, output_type, debug_info);
            },
            py::arg("inputs"),
            py::arg("output"),
            py::arg("dims"),
            py::arg("out_indices"),
            py::arg("in_indices"),
            py::arg("input_types"),
            py::arg("output_type"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_load_const_op",
            &PyStructuredSDFGBuilder::add_load_const_op,
            py::arg("output"),
            py::arg("type"),
            py::arg("buffer"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_block",
            &PyStructuredSDFGBuilder::add_block,
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_access",
            &PyStructuredSDFGBuilder::add_access,
            py::arg("block"),
            py::arg("name"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_constant",
            &PyStructuredSDFGBuilder::add_constant,
            py::arg("block"),
            py::arg("value"),
            py::arg("type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_tasklet",
            &PyStructuredSDFGBuilder::add_tasklet,
            py::arg("block"),
            py::arg("code"),
            py::arg("inputs"),
            py::arg("outputs"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_cmath",
            &PyStructuredSDFGBuilder::add_cmath,
            py::arg("block"),
            py::arg("func"),
            py::arg("primitive_type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_malloc",
            &PyStructuredSDFGBuilder::add_malloc,
            py::arg("block"),
            py::arg("size"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_malloc_block",
            &PyStructuredSDFGBuilder::add_malloc_block,
            py::arg("container"),
            py::arg("size"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_memset",
            &PyStructuredSDFGBuilder::add_memset,
            py::arg("block"),
            py::arg("value"),
            py::arg("num"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_memcpy",
            &PyStructuredSDFGBuilder::add_memcpy,
            py::arg("block"),
            py::arg("count"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_memcpy_block",
            &PyStructuredSDFGBuilder::add_memcpy_block,
            py::arg("src_container"),
            py::arg("dst_container"),
            py::arg("count"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_free",
            &PyStructuredSDFGBuilder::add_free,
            py::arg("block"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference
        )
        .def(
            "add_free_block",
            &PyStructuredSDFGBuilder::add_free_block,
            py::arg("container"),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_barrier_local_block",
            &PyStructuredSDFGBuilder::add_barrier_local_block,
            py::arg("debug_info") = sdfg::DebugInfo(),
            "Add a block-local thread barrier (__syncthreads) to the current sequence"
        )
        .def(
            "add_atomic_accumulate",
            &PyStructuredSDFGBuilder::add_atomic_accumulate,
            py::arg("block"),
            py::arg("data_type"),
            py::arg("implementation_type"),
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference,
            "Add an atomic-accumulate library node; implementation_type is 'CUDA', 'ROCm', or 'CPU'"
        )
        .def(
            "add_cuda_offloading_block",
            &PyStructuredSDFGBuilder::add_cuda_offloading_block,
            py::arg("host_container"),
            py::arg("dev_container"),
            py::arg("direction"),
            py::arg("lifecycle"),
            py::arg("data_type"),
            py::arg("size"),
            py::arg("device_id") = "0",
            py::arg("debug_info") = sdfg::DebugInfo(),
            "Add a CUDA data-offloading block (cudaMalloc/cudaMemcpy/cudaFree) to the current sequence"
        )
        .def(
            "add_rocm_offloading_block",
            &PyStructuredSDFGBuilder::add_rocm_offloading_block,
            py::arg("host_container"),
            py::arg("dev_container"),
            py::arg("direction"),
            py::arg("lifecycle"),
            py::arg("data_type"),
            py::arg("size"),
            py::arg("device_id") = "0",
            py::arg("debug_info") = sdfg::DebugInfo(),
            "Add a ROCm data-offloading block (hipMalloc/hipMemcpy/hipFree) to the current sequence"
        )
        .def(
            "is_hoistable_size",
            &PyStructuredSDFGBuilder::is_hoistable_size,
            py::arg("size_expr"),
            "Check if a size expression only depends on function arguments (can be hoisted to function entry)"
        )
        .def(
            "insert_block_at_root_start",
            &PyStructuredSDFGBuilder::insert_block_at_root_start,
            py::arg("debug_info") = sdfg::DebugInfo(),
            py::return_value_policy::reference,
            "Insert a block at the very beginning of the root sequence"
        )
        .def("get_sizeof", &PyStructuredSDFGBuilder::get_sizeof, py::arg("type"))
        .def(
            "add_reference_memlet",
            &PyStructuredSDFGBuilder::add_reference_memlet,
            py::arg("block"),
            py::arg("src"),
            py::arg("dst"),
            py::arg("subset") = "",
            py::arg("type") = nullptr,
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_dereference_memlet",
            &PyStructuredSDFGBuilder::add_dereference_memlet,
            py::arg("block"),
            py::arg("src"),
            py::arg("dst"),
            py::arg("derefs_src") = true,
            py::arg("type") = nullptr,
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_memlet",
            [](PyStructuredSDFGBuilder& self,
               sdfg::structured_control_flow::Block& block,
               sdfg::data_flow::DataFlowNode& src,
               std::string src_conn,
               sdfg::data_flow::DataFlowNode& dst,
               std::string dst_conn,
               std::string subset,
               py::object type_obj,
               const sdfg::DebugInfo& debug_info) {
                const sdfg::types::IType* type = nullptr;
                if (!type_obj.is_none()) {
                    if (py::isinstance<sdfg::types::Pointer>(type_obj)) {
                        type = &type_obj.cast<const sdfg::types::Pointer&>();
                    } else if (py::isinstance<sdfg::types::Scalar>(type_obj)) {
                        type = &type_obj.cast<const sdfg::types::Scalar&>();
                    } else if (py::isinstance<sdfg::types::Array>(type_obj)) {
                        type = &type_obj.cast<const sdfg::types::Array&>();
                    } else {
                        type = &type_obj.cast<const sdfg::types::IType&>();
                    }
                }
                self.add_memlet(block, src, src_conn, dst, dst_conn, subset, type, debug_info);
            },
            py::arg("block"),
            py::arg("src"),
            py::arg("src_conn"),
            py::arg("dst"),
            py::arg("dst_conn"),
            py::arg("subset") = "",
            py::arg("type") = py::none(),
            py::arg("debug_info") = sdfg::DebugInfo()
        )
        .def(
            "add_structure",
            [](PyStructuredSDFGBuilder& self, const std::string& name, py::list member_types) {
                std::vector<const sdfg::types::IType*> types;
                for (auto item : member_types) {
                    types.push_back(&item.cast<const sdfg::types::IType&>());
                }
                self.add_structure(name, types);
            },
            py::arg("name"),
            py::arg("member_types"),
            "Define a structure type with the given name and member types"
        );

    // Plugin infrastructure - global context and registration callback
    m.def(
        "_plugin_context",
        []() {
            return reinterpret_cast<uintptr_t>(&docc_context);
        },
        "Get native pointer to the global plugin context"
    );

    m.def(
        "target_artifact",
        [](const std::string& target) -> py::object {
            auto* handler = docc_context.get_target_handler(target);
            auto* artifact = handler ? handler->safe_get_artifact() : nullptr;
            if (!artifact) {
                return py::none();
            }
            py::dict entry;
            entry["file"] = artifact->file;
            entry["kind"] = artifact->kind == docc::target::ArtifactKind::PythonModule ? "python_module"
                                                                                       : "shared_library";
            entry["loader"] = artifact->loader;
            entry["build"] = artifact->build;
            return entry;
        },
        py::arg("target"),
        "The target's own artifact as a dict of file, kind, loader and build; None if docc builds a C++ library"
    );

    m.def(
        "resolve_contraction_precision",
        [](const std::string& target, const std::optional<std::string>& spec) -> std::string {
            return sdfg::fp_math::resolve_contraction_precision(docc_context.get_target_handler(target), spec.value_or(""));
        },
        py::arg("target"),
        py::arg("spec") = py::none(),
        "How Float and Double matmuls compute for the target: spec if set, else the target's default; raises "
        "ValueError for a malformed spec"
    );

    m.def(
        "target_default_scalar_types",
        [](const std::string& target) {
            auto* handler = docc_context.get_target_handler(target);
            return std::make_pair(
                handler ? handler->safe_get_precision().literal_float : "float64",
                handler ? handler->safe_get_precision().literal_int : "int64"
            );
        },
        py::arg("target"),
        "Python literal (float, int) defaults for the target"
    );

    m.def(
        "target_default_einsum",
        [](const std::string& target) {
            auto* handler = docc_context.get_target_handler(target);
            return handler && handler->safe_get_lift_einsums();
        },
        py::arg("target"),
        "Whether Python contraction detection is enabled by default for the target"
    );

    m.def(
        "target_default_symbolic_shapes",
        [](const std::string& target) {
            auto* handler = docc_context.get_target_handler(target);
            return !handler || handler->symbolic_shapes;
        },
        py::arg("target"),
        "Whether the Python frontends parse array sizes as symbols by default for the target"
    );

    // Statistics
    m.def(
        "_enable_statistics",
        []() {
            sdfg::passes::CompileStatistics::enable();
            sdfg::passes::CodegenStatistics::instance().enable();
        },
        "Enable pass, pipeline, and analysis statistics collection"
    );
    m.def(
        "_statistics_enabled_by_env",
        &sdfg::passes::statistics_enabled_by_env,
        "Check if DOCC_STATISTICS envvar is set to 1"
    );
    m.def("_statistics_mode_by_env", &sdfg::passes::statistics_mode_env, "Return int value of DOCC_STATISTICS env var");
    m.def(
        "_statistics_report",
        [](int mode) {
            std::string result;
            result += sdfg::passes::CompileStatistics::instance()
                          .report(static_cast<sdfg::passes::CompileStatistics::ReportLevel>(mode));
            result += sdfg::passes::CodegenStatistics::instance().summary();
            return result;
        },
        "Get pass and pipeline statistics summary"
    );
    m.def(
        "_statistics_summary",
        []() {
            std::string result;
            result += sdfg::passes::CompileStatistics::instance().summary();
            result += sdfg::passes::CodegenStatistics::instance().summary();
            return result;
        },
        "Get pass and pipeline statistics summary"
    );

    // Runtime library search paths, resolved the same way the native compiler
    // driver resolves them (DefaultDoccPaths reconstructed from this extension
    // module's on-disk location). Used by the Python RTL loader to locate
    // libdaisy_rtl without guessing directory layouts.
    m.def(
        "_default_library_paths",
        []() {
            auto paths = docc::util::DefaultDoccPaths::from_lib_location(docc::util::find_lib_location());
            std::vector<std::string> result;
            for (const auto& p : paths->get_default_library_paths()) {
                result.push_back(p.string());
            }
            return result;
        },
        "Default runtime library search paths, matching the native compiler driver"
    );

    // Companion to _default_library_paths for the RTL headers (e.g.
    // <daisy_rtl/daisy_rtl.h>), resolved from the same DefaultDoccPaths.
    m.def(
        "_default_include_paths",
        []() {
            auto paths = docc::util::DefaultDoccPaths::from_lib_location(docc::util::find_lib_location());
            std::vector<std::string> result;
            for (const auto& p : paths->get_default_include_paths()) {
                result.push_back(p.string());
            }
            return result;
        },
        "Default include search paths, matching the native compiler driver"
    );
}
