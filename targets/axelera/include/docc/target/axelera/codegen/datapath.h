#pragma once

#include <optional>
#include <string>
#include <vector>

#include <sdfg/analysis/analysis.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_sdfg.h>
#include <sdfg/symbolic/symbolic.h>

#include "docc/target/axelera/machine.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

/// Operations of a DPU register program; each statement applies one.
/// DPU operations; Lut looks its first operand up in the table its second holds (see LookupTable).
enum class DpuOp { Copy, Add, Sub, Mul, Max, Min, Fma, Neg, Recip, Rsqrt, Sqrt, Sin, Cos, Log2, Exp2, Lut };

/// Element strides of the subset dimensions of @p type: {1} for a pointer, the row-major strides of a nested array of
/// constant extents, outermost first; empty for anything else.
std::vector<int64_t> element_strides(const types::IType& type);

/// Elements of a pointer or array container read or written at consecutive indices across the lanes.
struct DatapathStream {
    std::string container;
    /// Flat element index as a function of the lane variable.
    sdfg::symbolic::Expression index;
    types::PrimitiveType element = types::PrimitiveType::Float;
};

/// DPU register assignment: the next value popped from an input stream, a constant in every lane, a scalar an earlier
/// datapath left in memory (`uniform`), a lookup table's parameters (`table`, a value per lane), or an operation on
/// registers.
struct DpuInstruction {
    size_t destination;
    std::optional<size_t> input_stream;
    std::optional<double> constant;
    std::optional<std::string> uniform;
    std::vector<double> table;
    DpuOp op = DpuOp::Copy;
    std::vector<size_t> operands;

    /// Whether the instruction applies an operation to registers, rather than loading a value.
    bool computes() const {
        return !input_stream && !constant && !uniform && table.empty();
    }
};

/**
 * Datapath of a loop body run once per lane: input streams feed the IFDs and the DPU runs the program. A map body
 * stores register `result` through the ODR to `output`; a reduction body instead folds it into its accumulator
 * with `combine`.
 */
struct DatapathPlan {
    std::vector<DatapathStream> inputs;
    std::optional<DatapathStream> output;
    std::optional<DpuOp> combine;
    std::vector<DpuInstruction> program;
    size_t result;
    size_t num_registers;
    /// Registers besides the result whose values must survive, such as all a row program's epilogue stores.
    std::vector<size_t> live;
};

/// Whether @p op is one of the DPU's functions (alto's dpu_unary), which not every generation has.
bool is_dpu_function(DpuOp op);

/**
 * Maps a loop body run once per lane onto a datapath of @p target; its streams must be contiguous (see
 * lane_obstacle). With an @p accumulator, the body must end by combining a value into that scalar instead of storing
 * to memory. Float scalars the body reads but never writes are uniform across lanes and loaded from memory. Floats
 * are stored to int8 only after `rint`, as the DPU rounds when it narrows. On a generation without DPU functions,
 * negation multiplies by -1 (see legalize).
 * @p max_inputs is two for ordinary IFD streams; stencil schedules multiplex more logical inputs in a local tile.
 * With a @p scalar_output, the body computes that float scalar from uniforms and constants, which the datapath stores
 * as a uniform: a PWORD holding it in every lane.
 * @throws std::runtime_error naming the first construct a datapath cannot express
 */
DatapathPlan plan_datapath(
    const StructuredSDFG& sdfg,
    structured_control_flow::Sequence& body,
    const Arch& target,
    const std::string& accumulator = "",
    size_t max_inputs = 2,
    const std::string& scalar_output = ""
);

/// plan_datapath over the blocks @p body lists, e.g. one block of a longer sequence.
DatapathPlan plan_datapath(
    const StructuredSDFG& sdfg,
    const std::vector<structured_control_flow::ControlFlowNode*>& body,
    const Arch& target,
    const std::string& accumulator = "",
    size_t max_inputs = 2,
    const std::string& scalar_output = ""
);

/**
 * Rewrites @p plan for the DPU of @p target: without DPU functions, it computes them with lookup tables (see
 * lower_with_tables), and negation multiplies by -1, which is exact.
 * @throws std::runtime_error if @p plan needs a function @p target lacks that no tables compute (sin, cos)
 */
void legalize(DatapathPlan& plan, const Arch& target);

/**
 * A Reduce loop whose accumulator is set to a constant right before it and stored right after it, to
 * element 0 of a float array or to a float scalar, or, inside a map, to the element the map's counter selects. The
 * stored value may be computed from the accumulator first: at the top level in the block after the loop, inside a map
 * in all blocks after it, which may store elements in between and read them back.
 */
struct ReductionKernel {
    DpuOp combine;
    std::string accumulator;
    /// Positions of the initialization and of the blocks storing the result, `writeback` up to `end`, in the loop's
    /// parent sequence.
    size_t init;
    size_t writeback;
    size_t end;
    /// The one container these blocks store that is read elsewhere.
    DatapathStream output;
    /// The DPU program computing the stored value from the reduced value in register 0; empty if it stores that.
    DatapathPlan epilogue;
    /// In a row program: every array the blocks store, with the epilogue register holding its value, and the element
    /// per row they store at.
    std::vector<std::pair<std::string, size_t>> stores;
    sdfg::symbolic::Expression element;
    /// Whether the reduction starts from the element it stores rather than a constant, as each tile of a tiled
    /// reduction does: its result combines with what that element held.
    bool seeded = false;
};

/// The epilogue is legalized for the generation the options of @p analysis_manager select (see legalize). In a row
/// program (@p in_row_program), the blocks after the loop end at the next other node of the map's body, and the kernel
/// lists all they store (see ReductionKernel::stores) rather than choosing the one output, nor dropping what it needs
/// not.
/// @throws std::runtime_error naming why @p loop does not have that shape
ReductionKernel match_reduction(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Reduce& loop,
    bool in_row_program = false
);

} // namespace docc::target::axelera::codegen
