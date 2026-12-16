#pragma once

#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sdfg/passes/rpc/rpc_context.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_sdfg.h>

#include "sdfg/plugins/plugins.h"

class PyStructuredSDFGBuilder;

class PyStructuredSDFG {
    friend class PyStructuredSDFGBuilder;

private:
    sdfg::plugins::Context& docc_context_;
    std::unique_ptr<sdfg::StructuredSDFG> sdfg_;
    sdfg::Options options_;

    PyStructuredSDFG(sdfg::plugins::Context& ctx, std::unique_ptr<sdfg::StructuredSDFG>& sdfg);

public:
    static PyStructuredSDFG parse(sdfg::plugins::Context& ctx, const std::string& sdfg_text);

    static PyStructuredSDFG from_file(sdfg::plugins::Context& ctx, const std::string& file_path);

    /**
     * @brief Create a PyStructuredSDFG from a unique_ptr
     *
     * This factory method is used internally for operations like cutout
     * that create new SDFGs.
     */
    static PyStructuredSDFG from_sdfg(sdfg::plugins::Context& ctx, std::unique_ptr<sdfg::StructuredSDFG> sdfg);

    std::string name() const;

    void set_output_dir(const std::filesystem::path& dir);

    void set_option(const std::string& key, pybind11::object value);

    /// Access the per-SDFG option bag owned by this object.
    sdfg::Options& options() {
        return options_;
    }
    const sdfg::Options& options() const {
        return options_;
    }

    sdfg::plugins::Context& docc_context() const;

    sdfg::StructuredSDFG& sdfg() {
        return *sdfg_;
    }

    sdfg::structured_control_flow::Sequence& root() {
        return sdfg_->root();
    }

    const sdfg::types::IType& return_type() const;

    /// @brief The declaration of @p name as analysis::TypeAnalysis::declaration restores it (a copy).
    std::unique_ptr<sdfg::types::IType> declaration(const std::string& name) const;

    /// @brief The kind of @p name's declaration.
    sdfg::types::TypeID kind(const std::string& name) const;

    /// @brief The storage type of @p name's declaration.
    sdfg::types::StorageType storage_type(const std::string& name) const;

    /// @brief The declaration of the value container @p name; throws for pointers.
    const sdfg::types::IType& value_type(const std::string& name) const;

    bool exists(const std::string& name) const;

    bool is_argument(const std::string& name) const;

    bool is_transient(const std::string& name) const;

    std::vector<std::string> arguments() const;

    /// @brief Every container with its declaration (see declaration()).
    pybind11::dict containers() const;

    void validate();

    void einsum();

    void approximate_math();

    void widen_floats(const std::vector<sdfg::types::PrimitiveType>& types);

    /** @deprecated give targetOptions **/
    void expand();
    void expand(const std::string& target, const std::string& category);
    void expand(const docc::target::TargetOptions& options);

    void simplify(const docc::target::TargetOptions& options = {});

    void dump_debug(const std::string& type, bool dump_dot = true, bool dump_json = true);

    void dump(
        const std::filesystem::path& path,
        const std::string& type = "",
        bool dump_dot = false,
        bool dump_json = true,
        bool record_for_instrumentation = false
    );


    void schedule(const std::string& target, const std::string& category, bool remote_tuning = false);

    void schedule(const docc::target::TargetOptions& options, bool schedule_loops = true, bool normalize = true);

    /**
     * Run the device-resident argument promotion pass.
     *
     * Must be called after scheduling (offloading). If every pointer argument is only used by
     * boundary offloading nodes, all pointer arguments are flipped to device-resident storage so
     * that the generated code keeps the data on device (emitting device-to-device transfers).
     *
     * @param is_rocm select the ROCm (AMD) backend storage instead of CUDA (NVIDIA)
     * @return true if the SDFG was promoted to device residency, false otherwise
     */
    bool promote_device_residency(bool is_rocm);

    /**
     * Build the shared library containing the SDFG
     * @param output_folder will contain src and binary files
     * @param target
     * @param instrumentation_mode
     * @param capture_args
     * @param debug_build build with debug info
     * @param threads number of threads to use for the compile. 0 or negative means auto (max. hardware threads)
     * @return
     */
    std::string compile(
        const std::string& output_folder,
        const std::string& target,
        const std::string& instrumentation_mode = "",
        bool capture_args = false,
        bool debug_build = false,
        int threads = 0,
        bool reuse_sources = false
    ) const;

    std::string metadata(const std::string& key) const;

    void add_metadata(const std::string& key, const std::string& value);

    pybind11::dict loop_report() const;

    std::string to_json() const;

    std::string to_dot() const;

    std::string to_cpp() const;
};
