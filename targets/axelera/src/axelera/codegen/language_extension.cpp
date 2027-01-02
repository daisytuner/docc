#include "docc/target/axelera/codegen/language_extension.h"
#include "docc/target/axelera/legality/unsupported.h"

#include <bit>
#include <charconv>
#include <cmath>
#include <stdexcept>

#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

std::string AxScriptLanguageExtension::dpu_instruction(
    const codegen::DpuInstruction& instruction, const std::string& input, const std::vector<std::string>& operands
) {
    auto dtype = "\"" + dpu_type() + "\"";
    if (instruction.input_stream) {
        return "A.cast(" + input + ".pop(), " + dtype + ")";
    }
    if (instruction.constant) {
        return "A.cast(" + constant_buffer(*instruction.constant) + "[0], " + dtype + ")";
    }
    if (!instruction.table.empty()) {
        return "A.cast(" + lane_buffer(instruction.table) + "[0], " + dtype + ")";
    }
    if (instruction.uniform) {
        if (!is_uniform(*instruction.uniform)) {
            throw std::runtime_error("AxScript codegen: reading " + *instruction.uniform + " without a uniform buffer");
        }
        return "A.cast(" + buffer_name(*instruction.uniform) + "[0], " + dtype + ")";
    }
    return dpu_operation(instruction.op, operands);
}

namespace {

/// TIR expressions as AxScript spells them. Integer division and remainder become floor division and modulo, which
/// agree with C on the non-negative indices of tiles and pipeline stages.
class AxScriptSymbolicPrinter : public SymEngine::BaseVisitor<AxScriptSymbolicPrinter, SymEngine::CodePrinter> {
    /// `fn` applied to the operands pairwise, as the TIR intrinsics take two.
    template<typename Operands>
    std::string pairwise(const std::string& fn, const Operands& operands) {
        std::string result;
        for (auto& operand : operands) {
            result = result.empty() ? apply(operand) : fn + "(" + result + ", " + apply(operand) + ")";
        }
        return result;
    }

public:
    using SymEngine::CodePrinter::apply;
    using SymEngine::CodePrinter::bvisit;
    using SymEngine::CodePrinter::str_;

    void bvisit(const SymEngine::And& x) {
        str_ = pairwise("A.And", x.get_container());
    }

    void bvisit(const SymEngine::Or& x) {
        str_ = pairwise("A.Or", x.get_container());
    }

    void bvisit(const SymEngine::Not& x) {
        str_ = "A.Not(" + apply(x.get_arg()) + ")";
    }

    void bvisit(const SymEngine::Equality& x) {
        str_ = parenthesize(apply(x.get_args()[0]) + " == " + apply(x.get_args()[1]));
    }

    void bvisit(const SymEngine::Unequality& x) {
        str_ = parenthesize(apply(x.get_args()[0]) + " != " + apply(x.get_args()[1]));
    }

    void bvisit(const SymEngine::Min& x) {
        str_ = pairwise("A.min", x.get_args());
    }

    void bvisit(const SymEngine::Max& x) {
        str_ = pairwise("A.max", x.get_args());
    }

    void bvisit(const SymEngine::FunctionSymbol& x) {
        auto args = x.get_args();
        auto operand = [&](const sdfg::symbolic::Expression& arg) {
            bool atomic = SymEngine::is_a<SymEngine::Symbol>(*arg) ||
                          (SymEngine::is_a<SymEngine::Integer>(*arg) &&
                           !SymEngine::down_cast<const SymEngine::Integer&>(*arg).is_negative());
            return atomic ? apply(arg) : "(" + apply(arg) + ")";
        };
        if (x.get_name() == "idiv") {
            str_ = parenthesize(operand(args[0]) + " // " + operand(args[1]));
        } else if (x.get_name() == "imod") {
            str_ = parenthesize(operand(args[0]) + " % " + operand(args[1]));
        } else {
            legality::unsupported("function symbol " + x.get_name());
        }
    }
};

} // namespace

std::string AxScriptLanguageExtension::expression(const sdfg::symbolic::Expression expr) {
    AxScriptSymbolicPrinter printer;
    return printer.apply(bindings_.empty() ? expr : sdfg::symbolic::expand(sdfg::symbolic::subs(expr, bindings_)));
}

std::string AxScriptLanguageExtension::vector_type(types::PrimitiveType prim) const {
    switch (prim) {
        case types::PrimitiveType::Float:
            return "float32x" + std::to_string(PWORD_LANES);
        case types::PrimitiveType::Int8:
            return "int8x" + std::to_string(PWORD_LANES);
        default:
            throw std::runtime_error(
                std::string("AxScript codegen: buffers of ") + types::primitive_type_to_string(prim) +
                " are not supported"
            );
    }
}

std::string AxScriptLanguageExtension::dpu_type() {
    return "float18x" + std::to_string(PWORD_LANES);
}

std::string AxScriptLanguageExtension::dpu_operation(codegen::DpuOp op, const std::vector<std::string>& operands) const {
    switch (op) {
        case codegen::DpuOp::Copy:
            return operands.at(0);
        case codegen::DpuOp::Add:
            return operands.at(0) + " + " + operands.at(1);
        case codegen::DpuOp::Sub:
            return operands.at(0) + " - " + operands.at(1);
        case codegen::DpuOp::Mul:
            return operands.at(0) + " * " + operands.at(1);
        case codegen::DpuOp::Max:
            return "A.max(" + operands.at(0) + ", " + operands.at(1) + ")";
        case codegen::DpuOp::Min:
            return "A.min(" + operands.at(0) + ", " + operands.at(1) + ")";
        case codegen::DpuOp::Fma:
            return "A.dpu.ops.fma(" + operands.at(0) + ", " + operands.at(1) + ", " + operands.at(2) + ")";
        case codegen::DpuOp::Neg:
            return "A.dpu.ops.neg(" + operands.at(0) + ")";
        case codegen::DpuOp::Recip:
            return "A.dpu.ops.recip(" + operands.at(0) + ")";
        case codegen::DpuOp::Rsqrt:
            return "A.dpu.ops.rsqrt(" + operands.at(0) + ")";
        case codegen::DpuOp::Sqrt:
            return "A.dpu.ops.sqrt(" + operands.at(0) + ")";
        case codegen::DpuOp::Sin:
            return "A.dpu.ops.sin(" + operands.at(0) + ")";
        case codegen::DpuOp::Cos:
            return "A.dpu.ops.cos(" + operands.at(0) + ")";
        case codegen::DpuOp::Log2:
            return "A.dpu.ops.log2(" + operands.at(0) + ")";
        case codegen::DpuOp::Exp2:
            return "A.dpu.ops.exp2(" + operands.at(0) + ")";
        case codegen::DpuOp::Lut:
            return "A.dpu.ops.lut(" + operands.at(0) + ", " + operands.at(1) + ")";
    }
    throw std::invalid_argument("Invalid DpuOp");
}

std::string AxScriptLanguageExtension::lane_reduction(codegen::DpuOp op, const std::string& value) const {
    switch (op) {
        case codegen::DpuOp::Add:
            return "A.dpu.ops.add_reduce(" + value + ")";
        case codegen::DpuOp::Max:
            return "A.dpu.ops.max_reduce(" + value + ")";
        case codegen::DpuOp::Min:
            return "A.dpu.ops.min_reduce(" + value + ")";
        default:
            legality::unsupported("reducing lanes by this operation");
    }
}

std::string AxScriptLanguageExtension::constant_buffer(double value) {
    return lane_buffer({value});
}

std::string AxScriptLanguageExtension::lane_buffer(const std::vector<double>& lanes) {
    auto bits = [](const std::vector<double>& values) {
        std::vector<uint64_t> result;
        for (auto value : values) {
            result.push_back(std::bit_cast<uint64_t>(value));
        }
        return result;
    };
    // alto packs the constants a datapath reads into one buffer; a constant also read by a datapath with other
    // constants is left a temporary without its data. Constants are therefore shared only within a datapath.
    for (size_t k = 0; k < constants_.size(); ++k) {
        if (constant_datapaths_[k] == datapaths_ && bits(constants_[k]) == bits(lanes)) {
            return constant_name(k);
        }
    }
    constants_.push_back(lanes);
    constant_datapaths_.push_back(datapaths_);
    return constant_name(constants_.size() - 1);
}

std::string AxScriptLanguageExtension::constant_name(size_t k) {
    return "_docc_c" + std::to_string(k);
}

std::string AxScriptLanguageExtension::float_literal(double value) {
    if (std::isnan(value)) {
        return "float(\"nan\")";
    }
    if (std::isinf(value)) {
        return value > 0 ? "float(\"inf\")" : "float(\"-inf\")";
    }
    char buffer[32];
    auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    std::string text(buffer, result.ptr);
    if (text.find_first_of(".e") == std::string::npos) {
        text += ".0";
    }
    return text;
}

} // namespace docc::target::axelera::codegen
