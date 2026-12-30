#pragma once

#include <algorithm>
#include <map>
#include <optional>
#include <set>

#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/codegen/python_language_extension.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

/// AxScript (Axelera's TVMScript dialect, imported as `A`): Python expressions plus datapath types and DPU operations.
class AxScriptLanguageExtension : public PythonLanguageExtension {
private:
    size_t datapaths_ = 0;
    size_t partials_ = 0;
    std::vector<std::vector<double>> constants_;
    /// The datapath each constant buffer is read by: alto loses the data of a constant that datapaths read in
    /// different sets of constants, so every datapath reads its own.
    std::vector<size_t> constant_datapaths_;
    const Arch* generation_ = &metis();

public:
    using PythonLanguageExtension::PythonLanguageExtension;

    const std::string language() const override {
        return "AxScript";
    }

    /// TIR expression: `A.min`/`A.max`, `A.And`/`A.Or`/`A.Not`, and `//`/`%` for integer division and remainder.
    std::string expression(const sdfg::symbolic::Expression expr) override;

    /// dtype of a PWORD stream of @p prim elements, e.g. "float32x64".
    std::string vector_type(types::PrimitiveType prim) const;

    /// dtype of the DPU registers, which compute at reduced precision.
    static std::string dpu_type();

    /// DPU expression applying @p op to register expressions @p operands.
    std::string dpu_operation(codegen::DpuOp op, const std::vector<std::string>& operands) const;

    std::string dpu_instruction(
        const codegen::DpuInstruction& instruction, const std::string& input, const std::vector<std::string>& operands
    );

    /// DPU expression reducing the lanes of register @p value with @p op, broadcast back to all lanes.
    std::string lane_reduction(codegen::DpuOp op, const std::string& value) const;

    /// The generation of AI processors the module is for, whose DPU the datapaths are planned for.
    const Arch& generation() const {
        return *generation_;
    }

    void set_generation(const Arch& generation) {
        generation_ = &generation;
    }

    /// Distinguishes the stream and register names of each datapath in a module.
    /// A number for the next buffer of a reduction's partials, unique in the module.
    size_t next_partials() {
        return partials_++;
    }

    size_t next_datapath() {
        return datapaths_++;
    }

    /// Notes that a program copies rows element by element on an AI core's RISC-V, whose C function the module
    /// registers (see ProgramEmitter::emit_exact_copy).
    void use_copy_rows() {
        copy_rows_ = true;
    }

    bool uses_copy_rows() const {
        return copy_rows_;
    }

    /// Notes that a program zeroes rows of an L1 buffer on an AI core's RISC-V (see ProgramEmitter::zero_past_clip).
    void use_zero_rows() {
        zero_rows_ = true;
    }

    bool uses_zero_rows() const {
        return zero_rows_;
    }

    /// Notes that a program copies tiles of replayed loops on the AI cores' RISC-V (see ProgramEmitter::emit_tile_copy).
    void use_tile_copies() {
        tile_copies_ = true;
    }

    bool uses_tile_copies() const {
        return tile_copies_;
    }

    /// Name of the current datapath's constant buffer holding @p value in every lane, registering it on first use.
    std::string constant_buffer(double value);

    /// Name of the current datapath's constant buffer holding @p lanes, a value per lane, registering it on first use.
    std::string lane_buffer(const std::vector<double>& lanes);

    /// Lanes of the registered constant buffers, a single value for one in every lane; buffer k is named
    /// `constant_name(k)`.
    const std::vector<std::vector<double>>& constants() const {
        return constants_;
    }

    static std::string constant_name(size_t k);

    /// Python literal for @p value, spelling non-finite values as `float("inf")` etc.
    static std::string float_literal(double value);

    /// Declares @p container a matrix buffer of rows of @p row_pwords PWORDs rather than a flat PWORD array.
    void set_matrix(const std::string& container, int64_t row_pwords) {
        matrices_[container] = row_pwords;
    }

    /// PWORDs per row of a matrix buffer, 0 for a flat one.
    int64_t matrix_pwords(const std::string& container) const {
        auto it = matrices_.find(container);
        return it == matrices_.end() ? 0 : it->second;
    }

    /// Declares the buffer of @p container to hold @p elements elements, in whole PWORDs.
    void set_elements(const std::string& container, int64_t elements) {
        elements_[container] = elements;
    }

    /// The elements the buffer of @p container holds, if it has one.
    std::optional<int64_t> elements(const std::string& container) const {
        auto it = elements_.find(container);
        return it == elements_.end() ? std::nullopt : std::optional<int64_t>(it->second);
    }

    /// Declares the float scalar @p container stored to memory, one PWORD with the value in every lane.
    void add_uniform(const std::string& container) {
        uniforms_.insert(container);
    }

    bool is_uniform(const std::string& container) const {
        return uniforms_.contains(container);
    }

    /// Declares the float array @p container the results of a reduction per row, one PWORD per element with the value
    /// in every lane.
    void add_row_results(const std::string& container) {
        row_results_.insert(container);
    }

    bool is_row_results(const std::string& container) const {
        return row_results_.contains(container);
    }

    /// Names @p container @p name in the code emitted from now on, as an AI core names its local buffers.
    void set_buffer_name(const std::string& container, const std::string& name) {
        names_[container] = name;
    }

    std::string buffer_name(const std::string& container) const {
        auto it = names_.find(container);
        return it == names_.end() ? container : it->second;
    }

    /// Replaces counters in the expressions emitted from now on, as an AI core counts tiles and fixes its core.
    void set_bindings(const sdfg::symbolic::ExpressionMapping& bindings) {
        bindings_ = bindings;
    }

    const sdfg::symbolic::ExpressionMapping& bindings() const {
        return bindings_;
    }

    /// @p expr with the counters bound, its divisions of constants folded, such as a core's block of a collapsed map.
    sdfg::symbolic::Expression bound(const sdfg::symbolic::Expression& expr) const {
        return bindings_.empty() ? expr
                                 : sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(expr, bindings_)));
    }

private:
    bool copy_rows_ = false;
    bool zero_rows_ = false;
    bool tile_copies_ = false;
    std::map<std::string, int64_t> matrices_;
    std::map<std::string, int64_t> elements_;
    std::set<std::string> uniforms_;
    std::set<std::string> row_results_;
    std::map<std::string, std::string> names_;
    sdfg::symbolic::ExpressionMapping bindings_;
};

} // namespace docc::target::axelera::codegen
