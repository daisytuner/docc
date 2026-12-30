#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/container_sites.h"
#include "docc/target/axelera/analysis/declarations.h"
#include "docc/target/axelera/codegen/lookup_tables.h"
#include "docc/target/axelera/legality/unsupported.h"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <sdfg/analysis/users.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/return.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>

namespace docc::target::axelera::codegen {

using namespace sdfg;

namespace {

/// The name AxScript gives the DPU function @p op.
std::string function_name(DpuOp op) {
    switch (op) {
        case DpuOp::Neg:
            return "neg";
        case DpuOp::Recip:
            return "recip";
        case DpuOp::Rsqrt:
            return "rsqrt";
        case DpuOp::Sqrt:
            return "sqrt";
        case DpuOp::Sin:
            return "sin";
        case DpuOp::Cos:
            return "cos";
        case DpuOp::Log2:
            return "log2";
        case DpuOp::Exp2:
            return "exp2";
        default:
            return "";
    }
}

bool is_float_scalar(const types::IType& type) {
    auto scalar = dynamic_cast<const types::Scalar*>(&type);
    return scalar && scalar->primitive_type() == types::PrimitiveType::Float;
}

bool is_float_pointer(const types::IType& type) {
    auto pointer = dynamic_cast<const types::Pointer*>(&type);
    return pointer && pointer->has_pointee_type() && is_float_scalar(pointer->pointee_type());
}

/// An array of floats, nested arrays of rows of them included.
bool is_float_array(const types::IType& type) {
    const types::IType* element = &type;
    if (!dynamic_cast<const types::Array*>(element)) {
        return false;
    }
    while (auto array = dynamic_cast<const types::Array*>(element)) {
        element = &array->element_type();
    }
    return is_float_scalar(*element);
}

/// Element type of a pointer or (nested) array of scalars, which a stream walks through.
std::optional<types::PrimitiveType> streamed_element(const types::IType& type) {
    const types::IType* element = nullptr;
    if (auto pointer = dynamic_cast<const types::Pointer*>(&type); pointer && pointer->has_pointee_type()) {
        element = &pointer->pointee_type();
    } else if (auto array = dynamic_cast<const types::Array*>(&type)) {
        element = &array->element_type();
        while (auto inner = dynamic_cast<const types::Array*>(element)) {
            element = &inner->element_type();
        }
    }
    if (!dynamic_cast<const types::Scalar*>(element)) {
        return std::nullopt;
    }
    return element->primitive_type();
}

bool is_rounding(const data_flow::CodeNode& node) {
    auto cmath = dynamic_cast<const math::cmath::CMathNode*>(&node);
    return cmath && cmath->primitive_type() == types::PrimitiveType::Float &&
           (cmath->function() == math::cmath::CMathFunction::rint ||
            cmath->function() == math::cmath::CMathFunction::nearbyint);
}

/// The operation a reduction body folds into its accumulator.
std::optional<DpuOp> combine_op(const data_flow::CodeNode& node) {
    if (auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&node)) {
        return tasklet->code() == data_flow::TaskletCode::fp_add ? std::optional(DpuOp::Add) : std::nullopt;
    }
    if (auto cmath = dynamic_cast<const math::cmath::CMathNode*>(&node);
        cmath && cmath->primitive_type() == types::PrimitiveType::Float) {
        switch (cmath->function()) {
            case math::cmath::CMathFunction::fmax:
                return DpuOp::Max;
            case math::cmath::CMathFunction::fmin:
                return DpuOp::Min;
            default:
                return std::nullopt;
        }
    }
    return std::nullopt;
}

using Emit = std::function<size_t(DpuOp, std::vector<size_t>)>;

/// |x| beyond which tanh(x) rounds to +-1 in float18, whose significand has 11 bits.
constexpr double TANH_SATURATION = 9.0;

/// Largest |n| of the integer powers x^n computed by multiplying.
constexpr int MAX_INTEGER_EXPONENT = 8;
using Constant = std::function<size_t(double)>;

/// Emits the DPU statements computing @p node from registers @p x; returns the result register, if supported.
std::optional<size_t>
lower(const data_flow::CodeNode& node, const std::vector<size_t>& x, const Emit& emit, const Constant& constant) {
    if (auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&node)) {
        switch (tasklet->code()) {
            case data_flow::TaskletCode::assign:
                return emit(DpuOp::Copy, {x.at(0)});
            case data_flow::TaskletCode::fp_neg:
                return emit(DpuOp::Neg, {x.at(0)});
            case data_flow::TaskletCode::fp_add:
                return emit(DpuOp::Add, {x.at(0), x.at(1)});
            case data_flow::TaskletCode::fp_sub:
                return emit(DpuOp::Sub, {x.at(0), x.at(1)});
            case data_flow::TaskletCode::fp_mul:
                return emit(DpuOp::Mul, {x.at(0), x.at(1)});
            case data_flow::TaskletCode::fp_div:
                return emit(DpuOp::Mul, {x.at(0), emit(DpuOp::Recip, {x.at(1)})});
            default:
                return std::nullopt;
        }
    }
    auto cmath = dynamic_cast<const math::cmath::CMathNode*>(&node);
    if (!cmath || cmath->primitive_type() != types::PrimitiveType::Float) {
        return std::nullopt;
    }
    auto exp = [&](size_t value) {
        return emit(DpuOp::Exp2, {emit(DpuOp::Mul, {value, constant(std::numbers::log2e)})});
    };
    auto log = [&](size_t value) {
        return emit(DpuOp::Mul, {emit(DpuOp::Log2, {value}), constant(std::numbers::ln2)});
    };
    switch (cmath->function()) {
        case math::cmath::CMathFunction::rint:
        case math::cmath::CMathFunction::nearbyint:
            return emit(DpuOp::Copy, {x.at(0)});
        case math::cmath::CMathFunction::fmax:
            return emit(DpuOp::Max, {x.at(0), x.at(1)});
        case math::cmath::CMathFunction::fmin:
            return emit(DpuOp::Min, {x.at(0), x.at(1)});
        case math::cmath::CMathFunction::fabs:
            return emit(DpuOp::Max, {x.at(0), emit(DpuOp::Neg, {x.at(0)})});
        case math::cmath::CMathFunction::sqrt:
            return emit(DpuOp::Sqrt, {x.at(0)});
        case math::cmath::CMathFunction::sin:
            return emit(DpuOp::Sin, {x.at(0)});
        case math::cmath::CMathFunction::cos:
            return emit(DpuOp::Cos, {x.at(0)});
        case math::cmath::CMathFunction::log2:
            return emit(DpuOp::Log2, {x.at(0)});
        case math::cmath::CMathFunction::exp2:
            return emit(DpuOp::Exp2, {x.at(0)});
        case math::cmath::CMathFunction::exp:
            return exp(x.at(0));
        case math::cmath::CMathFunction::log:
            return log(x.at(0));
        case math::cmath::CMathFunction::exp10:
            return emit(DpuOp::Exp2, {emit(DpuOp::Mul, {x.at(0), constant(std::numbers::log2e / std::numbers::log10e)})});
        case math::cmath::CMathFunction::log10:
            return emit(DpuOp::Mul, {emit(DpuOp::Log2, {x.at(0)}), constant(std::numbers::log10e * std::numbers::ln2)});
        case math::cmath::CMathFunction::expm1:
            return emit(DpuOp::Sub, {exp(x.at(0)), constant(1.0)});
        case math::cmath::CMathFunction::log1p:
            return log(emit(DpuOp::Add, {x.at(0), constant(1.0)}));
        case math::cmath::CMathFunction::tan:
            return emit(DpuOp::Mul, {emit(DpuOp::Sin, {x.at(0)}), emit(DpuOp::Recip, {emit(DpuOp::Cos, {x.at(0)})})});
        case math::cmath::CMathFunction::sinh:
        case math::cmath::CMathFunction::cosh: {
            // (e^x -+ e^-x) / 2
            auto e = exp(x.at(0));
            auto op = cmath->function() == math::cmath::CMathFunction::sinh ? DpuOp::Sub : DpuOp::Add;
            return emit(DpuOp::Mul, {emit(op, {e, emit(DpuOp::Recip, {e})}), constant(0.5)});
        }
        case math::cmath::CMathFunction::tanh: {
            // 1 - 2 / (e^2x + 1), on x clamped to where tanh is +-1 in float18, so that e^2x cannot overflow.
            auto clamped =
                emit(DpuOp::Min, {emit(DpuOp::Max, {x.at(0), constant(-TANH_SATURATION)}), constant(TANH_SATURATION)});
            auto e = emit(DpuOp::Exp2, {emit(DpuOp::Mul, {clamped, constant(2 * std::numbers::log2e)})});
            auto fraction = emit(DpuOp::Recip, {emit(DpuOp::Add, {e, constant(1.0)})});
            return emit(DpuOp::Sub, {constant(1.0), emit(DpuOp::Mul, {fraction, constant(2.0)})});
        }
        case math::cmath::CMathFunction::fdim:
            return emit(DpuOp::Max, {emit(DpuOp::Sub, {x.at(0), x.at(1)}), constant(0.0)});
        case math::cmath::CMathFunction::hypot:
            return emit(
                DpuOp::Sqrt,
                {emit(DpuOp::Add, {emit(DpuOp::Mul, {x.at(0), x.at(0)}), emit(DpuOp::Mul, {x.at(1), x.at(1)})})}
            );
        default:
            return std::nullopt;
    }
}

/// The value of a numeric constant such as "2.0", "-inf" or "1.5f".
std::optional<double> constant_value(const data_flow::ConstantNode& node) {
    const char* begin = node.data().c_str();
    char* end = nullptr;
    double value = std::strtod(begin, &end);
    std::string_view rest(end);
    if (end == begin || !(rest.empty() || rest == "f" || rest == "F")) {
        return std::nullopt;
    }
    return value;
}

/// `0 - x`, which the frontend emits for `-x` on arrays.
bool is_negation(const data_flow::CodeNode& node, const std::vector<const data_flow::Memlet*>& inputs) {
    auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&node);
    if (!tasklet || tasklet->code() != data_flow::TaskletCode::fp_sub) {
        return false;
    }
    auto zero = dynamic_cast<const data_flow::ConstantNode*>(&inputs.at(0)->src());
    return zero && constant_value(*zero) == 0.0;
}

/// The exponent of a float power whose exponent is constant, as torch squares and takes roots.
std::optional<double>
constant_exponent(const data_flow::CodeNode& node, const std::vector<const data_flow::Memlet*>& inputs) {
    auto cmath = dynamic_cast<const math::cmath::CMathNode*>(&node);
    if (!cmath || cmath->function() != math::cmath::CMathFunction::pow ||
        cmath->primitive_type() != types::PrimitiveType::Float || inputs.size() != 2) {
        return std::nullopt;
    }
    auto exponent = dynamic_cast<const data_flow::ConstantNode*>(&inputs.at(1)->src());
    return exponent ? constant_value(*exponent) : std::nullopt;
}

/// Emits `x^exponent` for the exponents the DPU computes by multiplying, taking roots and reciprocals: small integers,
/// 1/2 and -1/2.
std::optional<size_t> lower_power(size_t x, double exponent, const Emit& emit, const Constant& constant) {
    if (exponent == 0.5) {
        return emit(DpuOp::Sqrt, {x});
    }
    if (exponent == -0.5) {
        return emit(DpuOp::Rsqrt, {x});
    }
    if (exponent != std::trunc(exponent) || std::abs(exponent) > MAX_INTEGER_EXPONENT) {
        return std::nullopt;
    }
    auto n = static_cast<int>(std::abs(exponent));
    if (n == 0) {
        return emit(DpuOp::Copy, {constant(1.0)});
    }
    // Square-and-multiply over the bits of n, most significant first.
    auto power = x;
    for (int bit = std::bit_width(static_cast<unsigned>(n)) - 2; bit >= 0; --bit) {
        power = emit(DpuOp::Mul, {power, power});
        if (n & (1 << bit)) {
            power = emit(DpuOp::Mul, {power, x});
        }
    }
    if (exponent < 0) {
        return emit(DpuOp::Recip, {power});
    }
    return power == x ? emit(DpuOp::Copy, {x}) : power;
}

std::string describe(const data_flow::CodeNode& node) {
    if (auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&node)) {
        auto code = tasklet->code();
        if (code == data_flow::TaskletCode::fp_rem) {
            return "the float remainder";
        }
        if (code >= data_flow::TaskletCode::fp_oeq && code <= data_flow::TaskletCode::fp_uno) {
            return "a float comparison (the DPU has no select)";
        }
        if (code >= data_flow::TaskletCode::int_add) {
            return "integer arithmetic";
        }
        return "tasklet code " + std::to_string(static_cast<int>(code));
    }
    if (auto cmath = dynamic_cast<const math::cmath::CMathNode*>(&node)) {
        return "math function " + cmath->name() + " on " + types::primitive_type_to_string(cmath->primitive_type());
    }
    if (auto library_node = dynamic_cast<const data_flow::LibraryNode*>(&node)) {
        return "library node " + library_node->code().value();
    }
    return "code node";
}

DatapathStream stream_of(
    const StructuredSDFG& sdfg, const data_flow::AccessNode& access, const data_flow::Memlet& memlet, bool output
) {
    auto type_declaration = analysis::declaration(sdfg, access.data());
    const auto& type = *type_declaration;
    auto element = streamed_element(type);
    // int8 streams carry quantized values, which the DPU converts exactly.
    bool supported = element == types::PrimitiveType::Float || element == types::PrimitiveType::Int8;
    if (!supported) {
        legality::unsupported(
            (output ? "storing to " : "streaming ") + access.data() + " of type " + type.print(), "Axelera datapath"
        );
    }
    auto strides = element_strides(type);
    if (strides.empty() || memlet.subset().size() != strides.size()) {
        legality::unsupported("multi-dimensional access to " + access.data(), "Axelera datapath");
    }
    sdfg::symbolic::Expression index = sdfg::symbolic::zero();
    for (size_t k = 0; k < strides.size(); ++k) {
        index = sdfg::symbolic::add(index, sdfg::symbolic::mul(sdfg::symbolic::integer(strides[k]), memlet.subset().at(k)));
    }
    return {access.data(), sdfg::symbolic::expand(index), *element};
}

/// The single assignment `dst = src` a block holds, as (source node, memlet into the destination).
std::pair<const data_flow::DataFlowNode*, const data_flow::Memlet*>
single_assignment(structured_control_flow::Block& block, const std::string& what) {
    auto& dataflow = block.dataflow();
    if (std::ranges::distance(dataflow.nodes()) != 3) {
        legality::unsupported(what + " that does more than one assignment", "Axelera datapath");
    }
    for (auto& node : dataflow.nodes()) {
        auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&node);
        if (!tasklet) {
            continue;
        }
        if (tasklet->code() != data_flow::TaskletCode::assign) {
            legality::unsupported(what + " that computes instead of assigning", "Axelera datapath");
        }
        auto& iedge = *dataflow.in_edges(*tasklet).begin();
        auto& oedge = *dataflow.out_edges(*tasklet).begin();
        return {&iedge.src(), &oedge};
    }
    legality::unsupported(what + " without an assignment", "Axelera datapath");
}

double identity(DpuOp combine) {
    switch (combine) {
        case DpuOp::Add:
            return 0.0;
        case DpuOp::Max:
            return -std::numeric_limits<double>::infinity();
        case DpuOp::Min:
            return std::numeric_limits<double>::infinity();
        default:
            legality::unsupported("this reduction operation", "Axelera datapath");
    }
}

} // namespace

std::vector<int64_t> element_strides(const types::IType& type) {
    if (dynamic_cast<const types::Pointer*>(&type)) {
        return {1};
    }
    std::vector<int64_t> extents;
    const types::IType* level = &type;
    while (auto array = dynamic_cast<const types::Array*>(level)) {
        if (!SymEngine::is_a<SymEngine::Integer>(*array->num_elements())) {
            return {};
        }
        extents.push_back(SymEngine::down_cast<const SymEngine::Integer&>(*array->num_elements()).as_int());
        level = &array->element_type();
    }
    std::vector<int64_t> strides(extents.size());
    int64_t stride = 1;
    for (size_t k = extents.size(); k-- > 0;) {
        strides[k] = stride;
        stride *= extents[k];
    }
    return strides;
}

bool is_dpu_function(DpuOp op) {
    return !function_name(op).empty();
}

namespace {

/// Rewrites @p plan's `recip(sqrt(x))` as `rsqrt(x)`, one DPU function where there were two, then drops the
/// computations nothing reads any more. Stream pops stay, as each takes the next element of its stream.
void simplify(DatapathPlan& plan) {
    std::vector<size_t> writes(plan.num_registers, 0);
    std::vector<const DpuInstruction*> producer(plan.num_registers, nullptr);
    for (auto& instruction : plan.program) {
        ++writes.at(instruction.destination);
        producer[instruction.destination] = &instruction;
    }
    bool rewritten = false;
    for (auto& instruction : plan.program) {
        if (!instruction.computes() || instruction.op != DpuOp::Recip || instruction.operands.size() != 1) {
            continue;
        }
        auto root = instruction.operands.front();
        auto* sqrt = producer.at(root);
        if (writes[root] != 1 || !sqrt || !sqrt->computes() || sqrt->op != DpuOp::Sqrt ||
            writes.at(sqrt->operands.front()) != 1) {
            continue;
        }
        instruction.op = DpuOp::Rsqrt;
        instruction.operands = {sqrt->operands.front()};
        rewritten = true;
    }
    if (!rewritten) {
        return;
    }
    std::vector<bool> needed(plan.num_registers, false);
    needed.at(plan.result) = true;
    for (auto reg : plan.live) {
        needed.at(reg) = true;
    }
    for (auto& instruction : std::ranges::reverse_view(plan.program)) {
        if (needed[instruction.destination] || instruction.input_stream) {
            for (auto operand : instruction.operands) {
                needed.at(operand) = true;
            }
        }
    }
    std::erase_if(plan.program, [&](auto& instruction) {
        return (instruction.computes() || instruction.constant) && !needed[instruction.destination];
    });
}

} // namespace

void legalize(DatapathPlan& plan, const Arch& target) {
    simplify(plan);
    if (target.has_dpu_functions()) {
        return;
    }
    // The constants, the program's own and those the lowered functions share with it, and the tables load once each,
    // right before their first use: they depend on nothing, and alto's register allocation fails on programs that
    // keep many of them live.
    std::vector<DpuInstruction> loads;
    std::vector<DpuInstruction> program;
    std::vector<std::pair<double, size_t>> constants;
    std::vector<std::pair<std::vector<double>, size_t>> tables;
    for (auto& instruction : plan.program) {
        if (instruction.constant) {
            constants.emplace_back(*instruction.constant, instruction.destination);
            loads.push_back(instruction);
        }
    }
    DpuEmitter emit{
        .operation =
            [&](DpuOp op, std::vector<size_t> operands) {
                auto reg = plan.num_registers++;
                program.push_back({.destination = reg, .op = op, .operands = std::move(operands)});
                return reg;
            },
        .constant =
            [&](double value) {
                for (auto& [known, reg] : constants) {
                    if (std::bit_cast<uint64_t>(known) == std::bit_cast<uint64_t>(value)) {
                        return reg;
                    }
                }
                auto reg = plan.num_registers++;
                loads.push_back({.destination = reg, .constant = value});
                constants.emplace_back(value, reg);
                return reg;
            },
        .table =
            [&](const LookupTable& table) {
                auto lanes = table.lanes();
                for (auto& [known, reg] : tables) {
                    if (known == lanes) {
                        return reg;
                    }
                }
                auto reg = plan.num_registers++;
                loads.push_back({.destination = reg, .table = lanes});
                tables.emplace_back(std::move(lanes), reg);
                return reg;
            },
    };
    for (auto& instruction : plan.program) {
        if (instruction.constant) {
            continue;
        }
        if (!instruction.computes() || !is_dpu_function(instruction.op)) {
            program.push_back(instruction);
            continue;
        }
        auto result = lower_with_tables(instruction.op, instruction.operands.at(0), emit);
        if (!result) {
            legality::unsupported(
                function_name(instruction.op) + " on the DPU of " + target.name() +
                    ", which has no DPU functions and computes no tables for it,",
                "Axelera datapath"
            );
        }
        // The last instruction writes the result, which later ones read from the function's register.
        program.back().destination = instruction.destination;
    }
    std::unordered_map<size_t, const DpuInstruction*> pending;
    for (auto& load : loads) {
        pending[load.destination] = &load;
    }
    plan.program.clear();
    for (auto& instruction : program) {
        for (auto operand : instruction.operands) {
            if (auto it = pending.find(operand); it != pending.end()) {
                plan.program.push_back(*it->second);
                pending.erase(it);
            }
        }
        plan.program.push_back(instruction);
    }
    if (auto it = pending.find(plan.result); it != pending.end()) {
        plan.program.push_back(*it->second);
    }
}

DatapathPlan plan_datapath(
    const StructuredSDFG& sdfg,
    structured_control_flow::Sequence& body,
    const Arch& target,
    const std::string& accumulator,
    size_t max_inputs,
    const std::string& scalar_output
) {
    std::vector<structured_control_flow::ControlFlowNode*> nodes;
    for (size_t i = 0; i < body.size(); ++i) {
        nodes.push_back(&body.at(i));
    }
    return plan_datapath(sdfg, nodes, target, accumulator, max_inputs, scalar_output);
}

DatapathPlan plan_datapath(
    const StructuredSDFG& sdfg,
    const std::vector<structured_control_flow::ControlFlowNode*>& body,
    const Arch& target,
    const std::string& accumulator,
    size_t max_inputs,
    const std::string& scalar_output
) {
    DatapathPlan plan;
    plan.num_registers = 0;
    std::vector<size_t> popped;
    std::unordered_map<std::string, size_t> scalars;

    auto input_register = [&](const DatapathStream& stream) {
        for (size_t k = 0; k < plan.inputs.size(); ++k) {
            if (plan.inputs[k].container == stream.container && sdfg::symbolic::eq(plan.inputs[k].index, stream.index)) {
                return popped[k];
            }
        }
        if (plan.inputs.size() == max_inputs) {
            legality::unsupported(
                "more than " + std::to_string(max_inputs) + " input streams (" + stream.container + ")",
                "Axelera datapath"
            );
        }
        plan.inputs.push_back(stream);
        size_t reg = plan.num_registers++;
        plan.program.push_back({.destination = reg, .input_stream = plan.inputs.size() - 1});
        popped.push_back(reg);
        return reg;
    };

    std::vector<std::pair<double, size_t>> loaded;
    auto constant_register = [&](double value) {
        for (auto& [known, reg] : loaded) {
            if (std::bit_cast<uint64_t>(known) == std::bit_cast<uint64_t>(value)) {
                return reg;
            }
        }
        size_t reg = plan.num_registers++;
        plan.program.push_back({.destination = reg, .constant = value});
        loaded.emplace_back(value, reg);
        return reg;
    };

    auto uniform_register = [&](const std::string& scalar) {
        size_t reg = plan.num_registers++;
        plan.program.push_back({.destination = reg, .uniform = scalar});
        scalars[scalar] = reg;
        return reg;
    };

    std::unordered_set<std::string> written;
    for (size_t i = 0; i < body.size(); ++i) {
        if (auto block = dynamic_cast<structured_control_flow::Block*>(body.at(i))) {
            for (auto* access : block->dataflow().data_nodes()) {
                if (block->dataflow().in_degree(*access) > 0) {
                    written.insert(access->data());
                }
            }
        }
    }
    std::unordered_set<size_t> rounded;
    // Registers holding integer constants.
    std::unordered_set<size_t> integers;
    // The scalar holding the accumulator combined with a value, `t = acc + x; acc = t`, until it is stored.
    struct Combined {
        std::string scalar;
        DpuOp op;
        size_t value;
    };
    std::optional<Combined> combined;

    for (size_t i = 0; i < body.size(); ++i) {
        auto block = dynamic_cast<structured_control_flow::Block*>(body.at(i));
        if (!block) {
            legality::unsupported("control flow or symbol assignments inside a datapath", "Axelera datapath");
        }
        const auto& dataflow = block->dataflow();
        for (auto* node : dataflow.topological_sort()) {
            if (dynamic_cast<const data_flow::AccessNode*>(node)) {
                continue;
            }
            auto& code_node = static_cast<const data_flow::CodeNode&>(*node);
            if (plan.combine) {
                legality::unsupported("computing after the accumulator update", "Axelera datapath");
            }

            std::vector<size_t> operands;
            bool reads_accumulator = false;
            bool reads_combined = false;
            auto inputs = dataflow.in_edges_by_connector(code_node);
            bool negation = is_negation(code_node, inputs);
            auto exponent = constant_exponent(code_node, inputs);
            for (auto* iedge : inputs) {
                if (auto constant = dynamic_cast<const data_flow::ConstantNode*>(&iedge->src())) {
                    if ((negation && iedge == inputs.front()) || (exponent && iedge == inputs.back())) {
                        continue;
                    }
                    auto value = constant_value(*constant);
                    if (!value) {
                        legality::unsupported("the constant " + constant->data(), "Axelera datapath");
                    }
                    operands.push_back(constant_register(*value));
                    if (*value == std::nearbyint(*value)) {
                        integers.insert(operands.back());
                    }
                    continue;
                }
                auto& src = static_cast<const data_flow::AccessNode&>(iedge->src());
                auto type_declaration = analysis::declaration(sdfg, src.data());
                const auto& type = *type_declaration;
                if (!accumulator.empty() && src.data() == accumulator) {
                    reads_accumulator = true;
                } else if (combined && src.data() == combined->scalar) {
                    reads_combined = true;
                } else if (dynamic_cast<const types::Pointer*>(&type) || dynamic_cast<const types::Array*>(&type)) {
                    operands.push_back(input_register(stream_of(sdfg, src, *iedge, false)));
                } else if (is_float_scalar(type)) {
                    auto it = scalars.find(src.data());
                    if (it != scalars.end()) {
                        operands.push_back(it->second);
                    } else if (written.contains(src.data()) && scalar_output.empty()) {
                        // A scalar step runs once, so there it reads the value from before, as `s = s + x` does.
                        legality::unsupported(
                            "reading " + src.data() + " before the datapath computes it", "Axelera datapath"
                        );
                    } else {
                        operands.push_back(uniform_register(src.data()));
                    }
                } else {
                    legality::unsupported("operands of type " + type.print(), "Axelera datapath");
                }
            }

            auto& oedge = *dataflow.out_edges(code_node).begin();
            auto& dst = static_cast<const data_flow::AccessNode&>(oedge.dst());
            auto dst_type_declaration = analysis::declaration(sdfg, dst.data());
            const auto& dst_type = *dst_type_declaration;
            bool writes_accumulator = !accumulator.empty() && dst.data() == accumulator;
            auto emit = [&](DpuOp op, std::vector<size_t> args) {
                size_t reg = plan.num_registers++;
                plan.program.push_back({.destination = reg, .op = op, .operands = std::move(args)});
                return reg;
            };
            auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&code_node);
            auto cmath = dynamic_cast<const math::cmath::CMathNode*>(&code_node);
            if ((tasklet && tasklet->code() == data_flow::TaskletCode::fp_fma) ||
                (cmath && cmath->function() == math::cmath::CMathFunction::fma)) {
                legality::unsupported(
                    "a fused multiply-add, which rounds once: the DPU rounds the product and the sum (fuse_fma=False "
                    "computes a * b + c as written)",
                    "Axelera datapath"
                );
            }
            auto misuse = "using the accumulator " + accumulator + " other than to add to, max or min into it";
            if (reads_combined) {
                // acc = t stores the combined value.
                bool store = writes_accumulator && !reads_accumulator && operands.empty() && tasklet &&
                             tasklet->code() == data_flow::TaskletCode::assign;
                if (!store) {
                    legality::unsupported(misuse, "Axelera datapath");
                }
                plan.combine = combined->op;
                plan.result = combined->value;
                continue;
            }
            if (reads_accumulator || writes_accumulator) {
                auto op = combine_op(code_node);
                if (!reads_accumulator || operands.size() != 1 || !op) {
                    legality::unsupported(misuse, "Axelera datapath");
                }
                if (writes_accumulator) {
                    plan.combine = op;
                    plan.result = operands.front();
                } else if (is_float_scalar(dst_type) && !combined) {
                    combined = Combined{dst.data(), *op, operands.front()};
                } else {
                    legality::unsupported(misuse, "Axelera datapath");
                }
                continue;
            }

            auto lowered = negation   ? std::optional(emit(DpuOp::Neg, {operands.at(0)}))
                           : exponent ? lower_power(operands.at(0), *exponent, emit, constant_register)
                                      : lower(code_node, operands, emit, constant_register);
            if (!lowered) {
                legality::unsupported(describe(code_node) + " on the DPU", "Axelera datapath");
            }
            size_t reg = *lowered;
            // rint lowers to a copy, as only the int8 store rounds: its value must reach one unchanged.
            bool copies = tasklet && tasklet->code() == data_flow::TaskletCode::assign;
            if (!copies && std::ranges::any_of(operands, [&](size_t operand) {
                    return rounded.contains(operand);
                })) {
                legality::unsupported(
                    "computing with the result of rint, which the DPU rounds only when storing it to int8",
                    "Axelera datapath"
                );
            }
            if (is_rounding(code_node) ||
                (tasklet && tasklet->code() == data_flow::TaskletCode::assign && rounded.contains(operands.at(0)))) {
                rounded.insert(reg);
            }
            // An integer constant is its own rounding: a fill stores it to int8 as it is.
            if (tasklet && tasklet->code() == data_flow::TaskletCode::assign && integers.contains(operands.at(0))) {
                integers.insert(reg);
            }
            if (dynamic_cast<const types::Pointer*>(&dst_type) || dynamic_cast<const types::Array*>(&dst_type)) {
                if (!accumulator.empty()) {
                    legality::unsupported("storing to memory inside a reduction", "Axelera datapath");
                }
                if (plan.output) {
                    legality::unsupported("a second output", "Axelera datapath");
                }
                plan.output = stream_of(sdfg, dst, oedge, true);
                // C truncates where the DPU rounds, so only already rounded values may be narrowed.
                if (plan.output->element == types::PrimitiveType::Int8 && !rounded.contains(reg) &&
                    !integers.contains(reg)) {
                    legality::unsupported(
                        "storing floats to int8 " + dst.data() + " without rounding them with rint", "Axelera datapath"
                    );
                }
                if (plan.output->element != types::PrimitiveType::Int8 && rounded.contains(reg)) {
                    legality::unsupported("rint on the DPU, which rounds only when storing to int8,", "Axelera datapath");
                }
                plan.result = reg;
            } else if (is_float_scalar(dst_type)) {
                scalars[dst.data()] = reg;
                if (!scalar_output.empty() && dst.data() == scalar_output) {
                    plan.output = DatapathStream{.container = scalar_output, .index = sdfg::symbolic::zero()};
                    plan.result = reg;
                }
            } else {
                legality::unsupported("results of type " + dst_type.print(), "Axelera datapath");
            }
        }
    }

    if (accumulator.empty() && !plan.output) {
        legality::unsupported("a datapath without output", "Axelera datapath");
    }
    if (!accumulator.empty() && !plan.combine) {
        legality::unsupported("a reduction that never updates its accumulator " + accumulator, "Axelera datapath");
    }
    // An update in place reads each element before writing it, and no other: a stream reads ahead of the one writing.
    for (auto& input : plan.inputs) {
        if (plan.output && input.container == plan.output->container &&
            !sdfg::symbolic::eq(sdfg::symbolic::expand(input.index), sdfg::symbolic::expand(plan.output->index))) {
            legality::unsupported(
                "reading and writing " + input.container + " in one datapath, at different elements,",
                "Axelera datapath"
            );
        }
    }
    legalize(plan, target);
    return plan;
}

namespace {

/// Whether @p user touches the elements of its pointer, as match_reduction counts uses: through a non-empty subset, or
/// by handing it to a library node other than an allocation, as tile copies do.
bool user_touches_elements(sdfg::analysis::User& user) {
    if (std::ranges::any_of(user.subsets(), [](auto& subset) {
            return !subset.empty();
        })) {
        return true;
    }
    auto access = dynamic_cast<const data_flow::AccessNode*>(user.element());
    if (!access) {
        return false;
    }
    for (auto& memlet : access->get_parent().out_edges(*access)) {
        auto library = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
        if (library && !dynamic_cast<const stdlib::FreeNode*>(library) &&
            !dynamic_cast<const stdlib::MallocNode*>(library)) {
            return true;
        }
    }
    return false;
}

/// The uses of @p access as Users classifies them (see LegacyUserVisitor), whether each touches elements (see
/// user_touches_elements): first its write, then its read, each if it has one.
std::vector<std::pair<sdfg::analysis::Use, bool>> access_uses(const data_flow::AccessNode& access) {
    std::vector<std::pair<sdfg::analysis::Use, bool>> uses;
    auto& dataflow = access.get_parent();
    bool library_reads = false;
    for (auto& memlet : dataflow.out_edges(access)) {
        auto library = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
        library_reads |= library && !dynamic_cast<const stdlib::FreeNode*>(library) &&
                         !dynamic_cast<const stdlib::MallocNode*>(library);
    }
    auto subsets_touch = [](auto&& memlets) {
        return std::ranges::any_of(memlets, [](auto& memlet) {
            return !memlet.subset().empty();
        });
    };
    if (dataflow.in_degree(access) > 0) {
        auto use = sdfg::analysis::Use::WRITE;
        for (auto& memlet : dataflow.in_edges(access)) {
            if (memlet.type() == data_flow::MemletType::Reference ||
                memlet.type() == data_flow::MemletType::Dereference_Src) {
                use = sdfg::analysis::Use::MOVE;
            }
        }
        uses.emplace_back(use, subsets_touch(dataflow.in_edges(access)) || library_reads);
    }
    if (dataflow.out_degree(access) > 0) {
        auto use = sdfg::analysis::Use::READ;
        for (auto& memlet : dataflow.out_edges(access)) {
            if (memlet.type() == data_flow::MemletType::Reference ||
                memlet.type() == data_flow::MemletType::Dereference_Dst) {
                use = sdfg::analysis::Use::VIEW;
            }
        }
        if (use == sdfg::analysis::Use::READ) {
            for (auto& memlet : dataflow.out_edges(access)) {
                auto library = dynamic_cast<const data_flow::LibraryNode*>(&memlet.dst());
                if (!library) {
                    continue;
                }
                auto meta = library->pointer_access_type(memlet);
                if (meta && meta->may_contain_writes() && !meta->may_contain_reads()) {
                    use = sdfg::analysis::Use::WRITE;
                    break;
                }
            }
        }
        // Users takes a write's subsets from the in-edges, a read's from the out-edges.
        bool touches = use == sdfg::analysis::Use::WRITE ? subsets_touch(dataflow.in_edges(access)) || library_reads
                                                         : subsets_touch(dataflow.out_edges(access)) || library_reads;
        uses.emplace_back(use, touches);
    }
    return uses;
}

/**
 * Whether anything outside the subtrees of @p excluded reads (or, if @p write, writes) @p container, a pointer or an
 * array, as Users records the uses that match_reduction counts, found without building Users: of a pointer, those
 * that touch its elements (see user_touches_elements), which uses as a symbol never do; of an array, every use, which
 * an array's name, never a symbol, has only in access nodes, reductions and returns.
 */
bool touches_elements_outside(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    const std::string& container,
    bool write,
    const std::vector<const structured_control_flow::ControlFlowNode*>& excluded
) {
    if (sdfg::symbolic::is_pointer(sdfg::symbolic::symbol(container))) {
        return false;
    }
    auto wanted = write ? sdfg::analysis::Use::WRITE : sdfg::analysis::Use::READ;
    bool every_use = dynamic_cast<const types::Pointer*>(&sdfg.type(container)) == nullptr;
    bool result = false;
    for (auto& site : analysis_manager.get<analysis::ContainerSites>().of(container)) {
        if (site.after_return) {
            continue;
        }
        bool used;
        if (site.access) {
            used = std::ranges::any_of(access_uses(*site.access), [&](auto use) {
                return use.first == wanted && (use.second || every_use);
            });
        } else if (dynamic_cast<const structured_control_flow::Return*>(site.node)) {
            used = every_use && !write;
        } else {
            used = true;
        }
        if (used && analysis::outside(site.node, excluded)) {
            result = true;
            break;
        }
    }
    return result;
}

} // namespace

ReductionKernel match_reduction(
    const StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Reduce& loop,
    bool in_row_program
) {
    if (loop.reductions().size() != 1) {
        legality::unsupported("a loop with several reductions", "Axelera datapath");
    }
    auto& reduction = loop.reductions().front();
    ReductionKernel kernel;
    kernel.accumulator = reduction.container;
    switch (reduction.operation) {
        case structured_control_flow::ReductionOperation::Add:
            kernel.combine = DpuOp::Add;
            break;
        case structured_control_flow::ReductionOperation::Max:
            kernel.combine = DpuOp::Max;
            break;
        case structured_control_flow::ReductionOperation::Min:
            kernel.combine = DpuOp::Min;
            break;
        default:
            legality::unsupported("this reduction operation", "Axelera datapath");
    }
    if (!is_float_scalar(sdfg.type(kernel.accumulator)) || !sdfg.is_transient(kernel.accumulator)) {
        legality::unsupported("reducing into " + kernel.accumulator + ", which is not a local float", "Axelera datapath");
    }

    auto parent = dynamic_cast<structured_control_flow::Sequence*>(loop.get_parent());
    int position = parent ? parent->index(loop) : -1;
    auto init = position > 0 ? dynamic_cast<structured_control_flow::Block*>(&parent->at(position - 1)) : nullptr;
    auto writeback = parent && position + 1 < static_cast<int>(parent->size())
                         ? dynamic_cast<structured_control_flow::Block*>(&parent->at(position + 1))
                         : nullptr;
    if (!init || !writeback) {
        legality::unsupported(
            "a reduction without its initialization right before and its store right after", "Axelera datapath"
        );
    }
    kernel.init = position - 1;
    kernel.writeback = position + 1;

    auto [start, init_memlet] = single_assignment(*init, "an accumulator initialization");
    auto constant = dynamic_cast<const data_flow::ConstantNode*>(start);
    auto& init_dst = static_cast<const data_flow::AccessNode&>(init_memlet->dst());
    // Or from an element of an array, which must be the one it stores (checked once the stores are known).
    auto seed = constant ? nullptr : dynamic_cast<const data_flow::AccessNode*>(start);
    if ((!constant && !seed) || init_dst.data() != kernel.accumulator) {
        legality::unsupported(
            "initializing " + kernel.accumulator + " from anything but a constant or the element it stores",
            "Axelera datapath"
        );
    }
    kernel.seeded = seed != nullptr;
    auto value = constant ? constant_value(*constant) : std::optional(identity(kernel.combine));
    if (!value) {
        legality::unsupported("the accumulator start value " + constant->data(), "Axelera datapath");
    }

    // Inside a map, each iteration stores its result to the element its counter selects, possibly offset.
    auto map = dynamic_cast<structured_control_flow::Map*>(parent->get_parent());
    std::optional<sdfg::symbolic::Expression> element;
    if (!map) {
        element = sdfg::symbolic::zero();
    }
    kernel.end = map ? parent->size() : kernel.writeback + 1;
    if (map && in_row_program) {
        // The epilogue ends at the next phase: a pass over the PWORDs, or the initialization of the next reduction,
        // the block right before it.
        kernel.end = kernel.writeback;
        while (kernel.end < parent->size() && dynamic_cast<structured_control_flow::Block*>(&parent->at(kernel.end)) &&
               !(kernel.end + 1 < parent->size() &&
                 dynamic_cast<structured_control_flow::Reduce*>(&parent->at(kernel.end + 1)))) {
            ++kernel.end;
        }
    }
    auto store_error = map ? "storing a reduction result other than to the element its map's counter selects"
                           : "storing the reduction result other than to element 0 of a float array or a local float";
    // Whether @p memlet into @p container reaches the element the map's iteration stores, its subset over nested
    // arrays taken as one index.
    auto at_element = [&](const data_flow::Memlet& memlet, const std::string& container) {
        auto strides = element_strides(sdfg.type(container));
        if (strides.empty() || memlet.subset().size() != strides.size()) {
            return false;
        }
        sdfg::symbolic::Expression index = sdfg::symbolic::zero();
        for (size_t k = 0; k < strides.size(); ++k) {
            index = sdfg::symbolic::add(index, sdfg::symbolic::mul(sdfg::symbolic::integer(strides[k]), memlet.subset().at(k)));
        }
        index = sdfg::symbolic::expand(index);
        if (!element) {
            if (sdfg::symbolic::uses(sdfg::symbolic::sub(index, map->indvar()), map->indvar())) {
                return false;
            }
            element = index;
        }
        return sdfg::symbolic::eq(index, *element);
    };

    // The blocks after the loop compute on the reduced value in register 0; elements they store read back as stored.
    auto& epilogue = kernel.epilogue;
    epilogue.num_registers = 1;
    std::unordered_map<std::string, size_t> values{{kernel.accumulator, 0}};
    std::vector<std::string> stored;
    std::vector<std::pair<double, size_t>> loaded;
    auto constant_register = [&](double value) {
        for (auto& [known, reg] : loaded) {
            if (std::bit_cast<uint64_t>(known) == std::bit_cast<uint64_t>(value)) {
                return reg;
            }
        }
        size_t reg = epilogue.num_registers++;
        epilogue.program.push_back({.destination = reg, .constant = value});
        loaded.emplace_back(value, reg);
        return reg;
    };
    auto emit = [&](DpuOp op, std::vector<size_t> args) {
        size_t reg = epilogue.num_registers++;
        epilogue.program.push_back({.destination = reg, .op = op, .operands = std::move(args)});
        return reg;
    };
    // The datapath seeds the accumulator with the first value; any other start combines with the reduced value, as
    // the reduction's operation is associative and commutative.
    if (*value != identity(kernel.combine)) {
        values[kernel.accumulator] = emit(kernel.combine, {0, constant_register(*value)});
    }
    for (size_t k = kernel.writeback; k < kernel.end; ++k) {
        auto block = dynamic_cast<structured_control_flow::Block*>(&parent->at(k));
        if (!block) {
            legality::unsupported("control flow after a reduction in a map", "Axelera datapath");
        }
        const auto& dataflow = block->dataflow();
        for (auto* node : dataflow.topological_sort()) {
            if (dynamic_cast<const data_flow::AccessNode*>(node)) {
                continue;
            }
            auto& code_node = static_cast<const data_flow::CodeNode&>(*node);
            auto inputs = dataflow.in_edges_by_connector(code_node);
            bool negation = is_negation(code_node, inputs);
            auto exponent = constant_exponent(code_node, inputs);
            std::vector<size_t> operands;
            for (auto* iedge : inputs) {
                if (auto constant = dynamic_cast<const data_flow::ConstantNode*>(&iedge->src())) {
                    if ((negation && iedge == inputs.front()) || (exponent && iedge == inputs.back())) {
                        continue;
                    }
                    auto number = constant_value(*constant);
                    if (!number) {
                        legality::unsupported("the constant " + constant->data(), "Axelera datapath");
                    }
                    operands.push_back(constant_register(*number));
                    continue;
                }
                auto& src = static_cast<const data_flow::AccessNode&>(iedge->src());
                auto type_declaration = analysis::declaration(sdfg, src.data());
                const auto& type = *type_declaration;
                bool array = is_float_pointer(type) || is_float_array(type);
                auto known = values.find(src.data());
                if (known != values.end() && (!array || at_element(*iedge, src.data()))) {
                    operands.push_back(known->second);
                } else if (array) {
                    legality::unsupported(
                        "reading " + src.data() + " after a reduction other than the element it stores there",
                        "Axelera datapath"
                    );
                } else if (is_float_scalar(type)) {
                    epilogue.program.push_back({.destination = epilogue.num_registers, .uniform = src.data()});
                    values[src.data()] = epilogue.num_registers;
                    operands.push_back(epilogue.num_registers++);
                } else {
                    legality::unsupported(
                        "reading " + src.data() + " of type " + type.print() + " after a reduction", "Axelera datapath"
                    );
                }
            }
            auto tasklet = dynamic_cast<const data_flow::Tasklet*>(&code_node);
            std::optional<size_t> result;
            if (tasklet && tasklet->code() == data_flow::TaskletCode::assign) {
                result = operands.at(0);
            } else if (negation) {
                result = emit(DpuOp::Neg, {operands.at(0)});
            } else if (exponent) {
                result = lower_power(operands.at(0), *exponent, emit, constant_register);
            } else {
                result = lower(code_node, operands, emit, constant_register);
            }
            if (!result) {
                legality::unsupported(describe(code_node) + " on the DPU", "Axelera datapath");
            }
            auto& oedge = *dataflow.out_edges(code_node).begin();
            auto& dst = static_cast<const data_flow::AccessNode&>(oedge.dst());
            auto dst_type_declaration = analysis::declaration(sdfg, dst.data());
            const auto& dst_type = *dst_type_declaration;
            if (is_float_pointer(dst_type) || is_float_array(dst_type)) {
                if (!at_element(oedge, dst.data())) {
                    legality::unsupported(store_error, "Axelera datapath");
                }
                if (std::ranges::find(stored, dst.data()) == stored.end()) {
                    stored.push_back(dst.data());
                }
            } else if (!is_float_scalar(dst_type)) {
                legality::unsupported("results of type " + dst_type.print() + " after a reduction", "Axelera datapath");
            } else if (!map && sdfg.is_transient(dst.data()) && std::ranges::find(stored, dst.data()) == stored.end()) {
                stored.push_back(dst.data());
            }
            values[dst.data()] = *result;
        }
    }

    if (seed && in_row_program) {
        legality::unsupported("a reduction in a row program that starts from an element", "Axelera datapath");
    }
    if (seed) {
        auto& seed_memlet = *init->dataflow().out_edges(*seed).begin();
        if (!map || !element || std::ranges::find(stored, seed->data()) == stored.end() ||
            !at_element(seed_memlet, seed->data())) {
            legality::unsupported(
                "initializing " + kernel.accumulator + " from an element other than the one it stores",
                "Axelera datapath"
            );
        }
    }
    if (in_row_program) {
        if (!element) {
            legality::unsupported("a reduction in a row program that stores no element per row", "Axelera datapath");
        }
        kernel.element = *element;
        for (auto& name : stored) {
            kernel.stores.emplace_back(name, values.at(name));
        }
        epilogue.result = kernel.stores.back().second;
        for (auto& [name, reg] : kernel.stores) {
            epilogue.live.push_back(reg);
        }
        legalize(epilogue, arch(analysis_manager.options()));
        return kernel;
    }

    // The result goes to the one container stored that is read elsewhere; reading or writing a pointer itself, as
    // allocating and freeing do, touches no element, while library nodes such as tile copies read its elements.
    auto& scope = map ? static_cast<structured_control_flow::ControlFlowNode&>(*map) : parent->at(kernel.writeback);
    // The loop reads its accumulator, which the epilogue may go on computing in, as with `mean /= n` on a scalar mean.
    std::vector<const structured_control_flow::ControlFlowNode*> excluded{&scope, &loop};
    // Of scalars, Users also counts uses as symbols in conditions and assignments, which the scan does not find.
    bool no_scalars = std::ranges::none_of(stored, [&](auto& name) {
        return dynamic_cast<const types::Scalar*>(&sdfg.type(name)) != nullptr;
    });
    std::function<bool(const std::string&, bool)> accessed_outside;
    if (no_scalars) {
        // Scanning for the few stored pointers and arrays is exact and avoids Users, a whole-program analysis that
        // every change evicts and that scheduling would otherwise rebuild once per loop.
        accessed_outside = [&](const std::string& name, bool write) {
            return touches_elements_outside(sdfg, analysis_manager, name, write, excluded);
        };
    } else {
        auto& users = analysis_manager.get<sdfg::analysis::Users>();
        auto inside = std::make_shared<sdfg::analysis::UsersView>(users, scope);
        auto folding = std::make_shared<sdfg::analysis::UsersView>(users, loop);
        accessed_outside = [&users, inside, folding, &sdfg](const std::string& name, bool write) {
            auto& uses = write ? users.writes(name) : users.reads(name);
            bool pointer = dynamic_cast<const types::Pointer*>(&sdfg.type(name)) != nullptr;
            return std::ranges::any_of(uses, [&](auto* user) {
                return !inside->contains(*user) && !folding->contains(*user) &&
                       (!pointer || user_touches_elements(*user));
            });
        };
    }
    std::vector<std::string> live;
    for (auto& name : stored) {
        if (!sdfg.is_transient(name) || accessed_outside(name, false)) {
            live.push_back(name);
        }
    }
    if (live.empty() && stored.size() == 1) {
        live = stored;
    }
    if (live.empty()) {
        legality::unsupported(store_error, "Axelera datapath");
    }
    if (live.size() > 1) {
        legality::unsupported(
            "storing the results of a reduction to both " + live[0] + " and " + live[1], "Axelera datapath"
        );
    }
    auto& out = live.front();
    // The ODR stores a whole PWORD, so nothing else may write the lanes next to the result: unless the map's results
    // fill whole PWORDs from a PWORD's start, up to the container's end at most, where only padding follows them.
    auto fills_pwords = [&] {
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        if (!map || !element) {
            return false;
        }
        // The lanes of a map split into PWORDs run from the stream loop's start to its bound.
        structured_control_flow::StructuredLoop* range = map;
        auto start = sdfg::symbolic::subs(*element, map->indvar(), map->init());
        auto* stream = dynamic_cast<structured_control_flow::StructuredLoop*>(map->get_parent()->get_parent());
        if (stream && sdfg::symbolic::uses(map->init(), stream->indvar())) {
            start = sdfg::symbolic::subs(start, stream->indvar(), stream->init());
            range = stream;
        }
        // So do loops around that run once, such as a block loop over one core.
        for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(*range)) {
            auto* outer = dynamic_cast<const structured_control_flow::StructuredLoop*>(node);
            auto once = outer ? sdfg::symbolic::constant(sdfg::symbolic::expand(outer->num_iterations())) : std::nullopt;
            if (outer && outer != range && once == 1) {
                start = sdfg::symbolic::subs(start, outer->indvar(), outer->init());
            }
        }
        auto first = sdfg::symbolic::constant(sdfg::symbolic::expand(start));
        auto bound = range->canonical_bound();
        auto end = bound.is_null() ? std::nullopt : sdfg::symbolic::constant(bound);
        auto origin = sdfg::symbolic::constant(range->init());
        auto count = end && origin ? std::optional(*end - *origin) : std::nullopt;
        auto step = sdfg::symbolic::constant(map->stride());
        auto elements = analysis::container_elements(const_cast<StructuredSDFG&>(sdfg), analysis_manager, out);
        // The start is a multiple of the lanes, as each block's of a map split over blocks of whole PWORDs.
        auto starts_pword = sdfg::symbolic::has_integer_coefficients(
            sdfg::symbolic::expand(sdfg::symbolic::div(sdfg::symbolic::expand(start), sdfg::symbolic::integer(lanes)))
        );
        return count && step == 1 && starts_pword &&
               (*count % lanes == 0 || (first && elements && *first + *count == *elements));
    };
    if (accessed_outside(out, true) && !fills_pwords()) {
        legality::unsupported(
            "storing the reduction result into " + out + ", which is also written elsewhere,", "Axelera datapath"
        );
    }
    kernel.output = {out, *element};
    if (seed && seed->data() != out) {
        legality::unsupported(
            "initializing " + kernel.accumulator + " from " + seed->data() + ", which is not where it stores its result",
            "Axelera datapath"
        );
    }

    // Only what the stored value needs runs.
    epilogue.result = values.at(out);
    std::vector<bool> needed(epilogue.num_registers);
    needed[epilogue.result] = true;
    for (auto& instruction : std::ranges::reverse_view(epilogue.program)) {
        if (needed[instruction.destination]) {
            for (auto operand : instruction.operands) {
                needed[operand] = true;
            }
        }
    }
    std::erase_if(epilogue.program, [&](auto& instruction) {
        return !needed[instruction.destination];
    });
    legalize(epilogue, arch(analysis_manager.options()));
    return kernel;
}

} // namespace docc::target::axelera::codegen
