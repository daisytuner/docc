#include "docc/target/axelera/instrumentation/dma_traffic.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <set>
#include <stdexcept>
#include <utility>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>

#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/legality/unsupported.h"
#include "docc/target/axelera/library_nodes/imc_load_node.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::instrumentation {

using namespace sdfg;

DmaTraffic exact_copy_traffic(const math::tensor::TensorLayout& global, const types::StorageType& storage, bool in) {
    DmaTraffic traffic;
    if (storage == StorageType_L1()) {
        return traffic;
    }
    auto bytes = analysis::exact_span(global).pwords * static_cast<int64_t>(PWORD_LANES) *
                 static_cast<int64_t>(sizeof(float));
    bool l2 = storage == StorageType_L2();
    (l2 ? traffic.l2_to_l1 : traffic.ddr_to_l1) += bytes;
    if (!in) {
        (l2 ? traffic.l1_to_l2 : traffic.l1_to_ddr) += bytes;
    }
    return traffic;
}

namespace {

int64_t constant(const sdfg::symbolic::Expression& expr, const sdfg::symbolic::ExpressionMapping& counters, const std::string& what) {
    auto value = sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(expr, counters)));
    if (!SymEngine::is_a<SymEngine::Integer>(*value)) {
        legality::unsupported("counting the DMA traffic of " + what + " " + value->__str__());
    }
    return SymEngine::down_cast<const SymEngine::Integer&>(*value).as_int();
}

bool in_ddr(const types::IType& type) {
    auto storage = type.storage_type();
    return (dynamic_cast<const types::Pointer*>(&type) || dynamic_cast<const types::Array*>(&type)) &&
           storage != StorageType_L1() && storage != StorageType_L2() && storage != StorageType_IMC();
}

int64_t element_bytes(types::PrimitiveType type) {
    return static_cast<int64_t>(types::bit_width(type) / 8);
}

/// Adds what @p node streams from and to DDR when it runs @p executions times, inside a lane loop if @p lanes.
void count_streams(
    const StructuredSDFG& sdfg,
    structured_control_flow::ControlFlowNode& node,
    int64_t executions,
    bool lanes,
    const sdfg::symbolic::ExpressionMapping& counters,
    const std::set<std::string>& in_registers,
    DmaTraffic& traffic
) {
    if (auto block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        // Each array accessed at one element is one stream, however many tasklets read it.
        std::set<std::pair<std::string, std::string>> streams[2];
        for (auto& memlet : block->dataflow().edges()) {
            for (bool write : {false, true}) {
                auto access = dynamic_cast<const data_flow::AccessNode*>(write ? &memlet.dst() : &memlet.src());
                if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) || memlet.subset().empty() ||
                    in_registers.contains(access->data())) {
                    continue;
                }
                auto type_declaration = analysis::declaration(sdfg, access->data());
                const auto& type = *type_declaration;
                bool l2 = (dynamic_cast<const types::Pointer*>(&type) || dynamic_cast<const types::Array*>(&type)) &&
                          type.storage_type() == StorageType_L2();
                if (!l2 && !in_ddr(type)) {
                    continue;
                }
                std::string element;
                for (auto& index : memlet.subset()) {
                    element += index->__str__() + ",";
                }
                if (!streams[write].insert({access->data(), element}).second) {
                    continue;
                }
                auto bytes = element_bytes(memlet.base_type().primitive_type()) *
                             (lanes ? 1 : static_cast<int64_t>(PWORD_LANES)) * executions;
                if (l2) {
                    (write ? traffic.l1_to_l2 : traffic.l2_to_l1) += bytes;
                } else {
                    (write ? traffic.streamed_out : traffic.streamed_in) += bytes;
                }
            }
        }
    } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        // Datapaths stream whole PWORDs, a partial last one too (see ScheduleType_Axelera::valid_lanes).
        auto& schedule = loop->schedule_type();
        int64_t iterations;
        if (auto valid = ScheduleType_Axelera::valid_lanes(schedule)) {
            iterations = (*valid + PWORD_LANES - 1) / PWORD_LANES;
        } else if (ScheduleType_Axelera::is(schedule, Level::Lane)) {
            iterations = PWORD_LANES;
        } else {
            iterations = constant(loop->num_iterations(), counters, "a datapath loop of");
        }
        bool lane = lanes || ScheduleType_Axelera::is(schedule, Level::Lane);
        count_streams(sdfg, loop->root(), executions * iterations, lane, counters, in_registers, traffic);
    } else if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t k = 0; k < sequence->size(); ++k) {
            count_streams(sdfg, sequence->at(k), executions, lanes, counters, in_registers, traffic);
        }
    } else {
        legality::unsupported(
            "counting the DMA traffic of control flow element " + std::to_string(node.element_id()) + " in a datapath"
        );
    }
}

/// The container connected to @p connector of @p node.
const std::string&
operand(structured_control_flow::Block& block, const data_flow::LibraryNode& node, const std::string& connector) {
    for (auto& memlet : block.dataflow().in_edges(node)) {
        if (memlet.dst_conn() == connector) {
            return static_cast<const data_flow::AccessNode&>(memlet.src()).data();
        }
    }
    legality::unsupported("counting the DMA traffic of a " + node.code().value() + " node without operand " + connector);
}

/// Adds what @p node moves in a program, with @p counters holding the values of the loop counters around it.
void count_program(
    const StructuredSDFG& sdfg,
    structured_control_flow::ControlFlowNode& node,
    sdfg::symbolic::ExpressionMapping& counters,
    const std::set<std::string>& row_results,
    const std::set<std::string>& in_registers,
    DmaTraffic& traffic
) {
    if (auto block = dynamic_cast<structured_control_flow::Block*>(&node)) {
        for (auto* library_node : block->dataflow().library_nodes()) {
            if (auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(library_node)) {
                bool in = copy->direction() == sdfg::tiles::CopyDirection::In;
                auto& local = operand(*block, *copy, in ? "_dst" : "_src");
                auto& global = operand(*block, *copy, in ? "_src" : "_dst");
                auto plan = analysis::clipped(*copy, counters);
                if (!plan) {
                    continue;
                }
                // Between two L1 arrays, the RISC-V copies the elements: no DMA moves them.
                if (sdfg.type(global).storage_type() == StorageType_L1() &&
                    sdfg.type(local).storage_type() == StorageType_L1()) {
                    continue;
                }
                if (analysis::needs_exact_copy(plan->src) || analysis::needs_exact_copy(plan->dst)) {
                    auto src = plan->src;
                    traffic += exact_copy_traffic(
                        math::tensor::TensorLayout(src.shape(), src.strides(), sdfg::symbolic::subs(src.offset(), counters)),
                        sdfg.type(global).storage_type(),
                        in
                    );
                    continue;
                }
                auto type_declaration = analysis::declaration(sdfg, local);
                const auto& type = *type_declaration;
                if (type.storage_type() != StorageType_L1()) {
                    legality::unsupported("counting the DMA traffic of a tile copy of " + local + ", which is not in L1,");
                }
                int64_t bytes = element_bytes(type.primitive_type());
                if (row_results.contains(local)) {
                    bytes *= static_cast<int64_t>(PWORD_LANES);
                }
                for (auto& extent : plan->src.shape()) {
                    bytes *= constant(extent, counters, "a tile copy of");
                }
                if (sdfg.type(global).storage_type() == StorageType_L1()) {
                    continue;
                }
                if (sdfg.type(global).storage_type() == StorageType_L2()) {
                    (in ? traffic.l2_to_l1 : traffic.l1_to_l2) += bytes;
                } else {
                    (in ? traffic.ddr_to_l1 : traffic.l1_to_ddr) += bytes;
                }
            } else if (auto copy = dynamic_cast<const math::tensor::TensorCopyNode*>(library_node)) {
                auto source = operand(*block, *copy, "X");
                auto target = operand(*block, *copy, "Y");
                int64_t bytes = element_bytes(analysis::declaration(sdfg, source)->primitive_type());
                for (auto& extent : copy->layout_x().shape()) {
                    bytes *= constant(extent, counters, "a tensor copy of");
                }
                // A dense copy from and to the start of its buffers moves whole PWORDs.
                auto dense = [](const math::tensor::TensorLayout& layout) {
                    return layout.dims() == 1 ? sdfg::symbolic::eq(layout.get_stride(0), sdfg::symbolic::one())
                                              : sdfg::symbolic::eq(layout.get_stride(0), layout.get_dim(1));
                };
                if (dense(copy->layout_x()) && dense(copy->layout_y()) &&
                    sdfg::symbolic::eq(copy->layout_x().offset(), sdfg::symbolic::zero()) &&
                    sdfg::symbolic::eq(copy->layout_y().offset(), sdfg::symbolic::zero())) {
                    bytes = (bytes + 255) / 256 * 256;
                }
                if (in_ddr(sdfg.type(source))) {
                    traffic.streamed_in += bytes;
                } else if (sdfg.type(source).storage_type() == StorageType_L2()) {
                    traffic.l2_to_l1 += bytes;
                }
                if (in_ddr(sdfg.type(target))) {
                    traffic.streamed_out += bytes;
                } else if (sdfg.type(target).storage_type() == StorageType_L2()) {
                    traffic.l1_to_l2 += bytes;
                }
            } else if (auto load = dynamic_cast<const library_nodes::ImcLoadNode*>(library_node)) {
                if (!in_ddr(sdfg.type(operand(*block, *load, "_src")))) {
                    continue;
                }
                int64_t bytes = 1;
                for (auto& extent : load->layout().shape()) {
                    bytes *= constant(extent, counters, "an IMC load of");
                }
                traffic.ddr_to_imc += bytes;
            }
        }
    } else if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
        auto& schedule = loop->schedule_type();
        if (ScheduleType_Axelera::is(schedule, Level::Row) || ScheduleType_Axelera::is(schedule, Level::Stream)) {
            count_streams(sdfg, *loop, 1, false, counters, in_registers, traffic);
            return;
        }
        auto trips =
            sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(sdfg::symbolic::subs(loop->num_iterations(), counters)));
        if (!SymEngine::is_a<SymEngine::Integer>(*trips)) {
            // A loop of trips known only at run time, as a time loop over arrays the program keeps in L1, counts only
            // if its iterations move nothing.
            DmaTraffic body;
            count_program(sdfg, loop->root(), counters, row_results, in_registers, body);
            if (body.total() != 0 || body.l2_to_l1 != 0 || body.l1_to_l2 != 0) {
                legality::unsupported("counting the DMA traffic of a loop of " + trips->__str__());
            }
            return;
        }
        auto iterations = SymEngine::down_cast<const SymEngine::Integer&>(*trips).as_int();
        auto init = sdfg::symbolic::subs(loop->init(), counters);
        for (int64_t k = 0; k < iterations; ++k) {
            counters[loop->indvar()] =
                sdfg::symbolic::expand(sdfg::symbolic::add(init, sdfg::symbolic::mul(loop->stride(), sdfg::symbolic::integer(k))));
            count_program(sdfg, loop->root(), counters, row_results, in_registers, traffic);
        }
        counters.erase(loop->indvar());
    } else if (auto sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t k = 0; k < sequence->size(); ++k) {
            count_program(sdfg, sequence->at(k), counters, row_results, in_registers, traffic);
        }
    } else if (auto branches = dynamic_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t k = 0; k < branches->size(); ++k) {
            auto condition = sdfg::symbolic::subs(branches->at(k).second, counters);
            if (sdfg::symbolic::is_true(condition)) {
                count_program(sdfg, branches->at(k).first, counters, row_results, in_registers, traffic);
            } else if (!sdfg::symbolic::is_false(condition)) {
                legality::unsupported("counting the DMA traffic of a branch on " + condition->__str__());
            }
        }
    } else {
        legality::unsupported(
            "counting the DMA traffic of control flow element " + std::to_string(node.element_id()) + " in a program"
        );
    }
}

} // namespace

int64_t DmaTraffic::total() const {
    return ddr_to_l1 + l1_to_ddr + ddr_to_imc + streamed_in + streamed_out + riscv_in + riscv_out;
}

DmaTraffic& DmaTraffic::operator+=(const DmaTraffic& other) {
    ddr_to_l1 += other.ddr_to_l1;
    l1_to_ddr += other.l1_to_ddr;
    ddr_to_imc += other.ddr_to_imc;
    streamed_in += other.streamed_in;
    streamed_out += other.streamed_out;
    l2_to_l1 += other.l2_to_l1;
    l1_to_l2 += other.l1_to_l2;
    riscv_in += other.riscv_in;
    riscv_out += other.riscv_out;
    return *this;
}

std::string DmaTraffic::describe() const {
    std::string result;
    for (auto [bytes, what] : {
             std::pair{ddr_to_l1, "DDR->L1"},
             std::pair{l1_to_ddr, "L1->DDR"},
             std::pair{ddr_to_imc, "DDR->IMC"},
             std::pair{streamed_in, "streamed in"},
             std::pair{streamed_out, "streamed out"},
             std::pair{l2_to_l1, "L2->L1"},
             std::pair{l1_to_l2, "L1->L2"},
             std::pair{riscv_in, "DDR->RISC-V"},
             std::pair{riscv_out, "RISC-V->DDR"},
         }) {
        if (bytes != 0) {
            result += (result.empty() ? "" : ", ") + std::to_string(bytes) + " B " + what;
        }
    }
    return result;
}

DmaTraffic dma_traffic(
    const StructuredSDFG& sdfg,
    structured_control_flow::StructuredLoop& step,
    const std::set<std::string>& row_results,
    const std::set<std::string>& in_registers
) {
    DmaTraffic traffic;
    sdfg::symbolic::ExpressionMapping counters;
    if (analysis::is_program(step)) {
        count_program(sdfg, step, counters, row_results, in_registers, traffic);
    } else {
        count_streams(sdfg, step, 1, false, counters, in_registers, traffic);
    }
    return traffic;
}


void emit_dma_counters(std::ostream& out, const DmaTraffic& traffic) {
    out << "# docc: bytes the DMA moves between DDR and the AI cores, over all cores: tile copies, IMC loads, and "
           "datapath streams straight from and to DDR."
        << std::endl;
    out << "_docc_dma_bytes = {\"ddr_to_l1\": " << traffic.ddr_to_l1 << ", \"l1_to_ddr\": " << traffic.l1_to_ddr
        << ", \"ddr_to_imc\": " << traffic.ddr_to_imc << ", \"streamed_in\": " << traffic.streamed_in
        << ", \"streamed_out\": " << traffic.streamed_out;
    if (traffic.riscv_in != 0 || traffic.riscv_out != 0) {
        out << ", \"riscv_in\": " << traffic.riscv_in << ", \"riscv_out\": " << traffic.riscv_out;
    }
    out << "}" << std::endl;
    if (traffic.l2_to_l1 != 0 || traffic.l1_to_l2 != 0) {
        out << "# docc: bytes the AI cores copy from and to L2, which they share; this traffic stays on the chip."
            << std::endl;
        out << "_docc_l2_bytes = {\"l2_to_l1\": " << traffic.l2_to_l1 << ", \"l1_to_l2\": " << traffic.l1_to_l2 << "}"
            << std::endl;
    }
}

} // namespace docc::target::axelera::instrumentation
