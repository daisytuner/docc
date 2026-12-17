#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

#include "docc/mlir/execution_engine.h"
#include "mlir/IR/BuiltinOps.h"

#include "sdfg/options.h"
#include "sdfg/plugins/plugins.h"
#include "sdfg/plugins/targets.h"
#include "sdfg/structured_sdfg.h"

namespace docc {
namespace mlir {

class MLIRProgram {
private:
    sdfg::plugins::Context& docc_context_;
    std::string mlir_str_;
    sdfg::Options options_;

    std::unordered_map<std::string, std::unique_ptr<sdfg::StructuredSDFG>> sdfgs_;

    std::filesystem::path base_folder_;

    bool sdfgs_converted_ = false;
    std::unordered_map<std::string, std::string> lib_paths_;

    void einsum(sdfg::StructuredSDFG& sdfg);

    void expand(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options);

    void simplify(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options);

    void schedule(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options);

    void dump(
        const sdfg::StructuredSDFG& sdfg,
        const std::filesystem::path& path,
        const std::string& type = "",
        bool dump_dot = false,
        bool dump_json = true
    );

    std::string compile(
        sdfg::StructuredSDFG& sdfg,
        const std::filesystem::path& output_folder,
        const std::string& target,
        const std::string& instrumentation_mode = "",
        bool capture_args = false,
        bool debug_build = false,
        int threads = 0,
        bool reuse_sources = false
    ) const;

    std::unique_ptr<ExecutionEngine>
    get_execution_engine(const std::string& sdfg_name, const target::TargetOptions& target_options);

protected:
    std::string sdfg_pipe(sdfg::StructuredSDFG& sdfg, const target::TargetOptions& target_options);

public:
    MLIRProgram(sdfg::plugins::Context& context, const std::string& mlir_str, const sdfg::Options& options = {});
    MLIRProgram(sdfg::plugins::Context& context, const ::mlir::ModuleOp& module_op, const sdfg::Options& options = {});

    void to_sdfgs();

    std::string sdfg_pipe(const std::string& sdfg_name, const target::TargetOptions& target_options);

    bool has_sdfg(const std::string& sdfg_name);

    const sdfg::StructuredSDFG& get_sdfg(const std::string& sdfg_name);

    template<typename Return, typename... Args>
    void call(const std::string& sdfg_name, const target::TargetOptions& target_options, Return out_buffer, Args... args) {
        std::unique_ptr<ExecutionEngine> engine = this->get_execution_engine(sdfg_name, target_options);
        engine->call(sdfg_name, out_buffer, std::forward<Args>(args)...);
    }
};

} // namespace mlir
} // namespace docc
