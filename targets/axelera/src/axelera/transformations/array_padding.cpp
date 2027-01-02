#include "docc/target/axelera/transformations/array_padding.h"
#include "docc/target/axelera/analysis/container_sites.h"
#include "docc/target/axelera/analysis/declarations.h"
#include "docc/target/axelera/transformations/flat_index.h"

#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/code_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/memory/layout.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/utils.h"

namespace docc::target::axelera::transformations {

using namespace sdfg;
using namespace sdfg::transformations;

namespace {

const std::string ROW_LENGTH = "axelera.row_length:";

struct Access {
    structured_control_flow::Block* block;
    data_flow::Memlet* memlet;
    /// The library node the memlet hands the container's pointer, if it does, and the operand's index.
    data_flow::LibraryNode* library = nullptr;
    int operand = -1;
};

/// The layout of a library node's operand of a matrix of @p shape stored @p pitch elements apart: rows stride by
/// multiples of the pitch, and the operand stays within a row at its other strides. None if it does not.
std::optional<math::tensor::TensorLayout> padded(
    const math::tensor::TensorLayout& layout,
    const std::vector<int64_t>& shape,
    int64_t pitch,
    const std::map<std::string, std::pair<int64_t, int64_t>>& ranges
) {
    auto origin = coordinates(layout.offset(), shape, ranges);
    if (!origin) {
        return std::nullopt;
    }
    auto column = sdfg::symbolic::constant(sdfg::symbolic::expand((*origin)[1]));
    if (!column) {
        return std::nullopt;
    }
    int64_t last = *column;
    sdfg::symbolic::MultiExpression strides;
    for (int d = 0; d < layout.dims(); ++d) {
        auto stride = sdfg::symbolic::constant(sdfg::symbolic::expand(layout.get_stride(d)));
        auto extent = sdfg::symbolic::constant(sdfg::symbolic::expand(layout.get_dim(d)));
        if (!stride || !extent || *stride < 0) {
            return std::nullopt;
        }
        if (*extent > 1 && *stride % shape[1] == 0) {
            strides.push_back(sdfg::symbolic::integer(*stride / shape[1] * pitch));
        } else {
            last += (*extent - 1) * *stride;
            strides.push_back(sdfg::symbolic::integer(*stride));
        }
    }
    if (last >= shape[1]) {
        return std::nullopt;
    }
    auto offset = sdfg::symbolic::add(sdfg::symbolic::mul((*origin)[0], sdfg::symbolic::integer(pitch)), (*origin)[1]);
    return math::tensor::TensorLayout(layout.shape(), strides, sdfg::symbolic::expand(offset));
}

/// The accesses to the elements of @p container, element by element or as library nodes' operands, and its
/// allocations; none if it is used otherwise, as in a while loop.
std::optional<std::pair<std::vector<Access>, std::vector<std::pair<structured_control_flow::Block*, stdlib::MallocNode*>>>> uses_of(
    StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager, const std::string& container
) {
    std::vector<Access> accesses;
    std::vector<std::pair<structured_control_flow::Block*, stdlib::MallocNode*>> allocations;
    std::set<structured_control_flow::Block*> blocks;
    for (auto& site : analysis_manager.get<analysis::ContainerSites>().of(container)) {
        if (!site.access || site.in_while || site.after_return) {
            return std::nullopt;
        }
        blocks.insert(const_cast<structured_control_flow::Block*>(static_cast<const structured_control_flow::Block*>(site.node)));
    }
    for (auto* block : blocks) {
        for (auto& memlet : block->dataflow().edges()) {
            for (bool reads : {true, false}) {
                auto* node = dynamic_cast<data_flow::AccessNode*>(reads ? &memlet.src() : &memlet.dst());
                if (!node || node->data() != container) {
                    continue;
                }
                auto* other = reads ? &memlet.dst() : &memlet.src();
                if (auto* malloc = dynamic_cast<stdlib::MallocNode*>(other)) {
                    allocations.emplace_back(block, malloc);
                } else if (dynamic_cast<stdlib::FreeNode*>(other)) {
                } else if (dynamic_cast<data_flow::CodeNode*>(other) && memlet.subset().size() == 1) {
                    accesses.push_back({block, &memlet});
                } else if (auto* library = dynamic_cast<data_flow::LibraryNode*>(other);
                           library && reads && memlet.subset().empty()) {
                    auto& inputs = library->inputs();
                    auto at = std::find(inputs.begin(), inputs.end(), memlet.dst_conn());
                    if (at == inputs.end()) {
                        return std::nullopt;
                    }
                    accesses.push_back({block, &memlet, library, static_cast<int>(at - inputs.begin())});
                } else {
                    return std::nullopt;
                }
            }
        }
    }
    return std::pair{accesses, allocations};
}

} // namespace

ArrayPadding::ArrayPadding(const std::string& container, int64_t rows, int64_t length, int64_t pitch)
    : container_(container), rows_(rows), length_(length), pitch_(pitch) {}

std::string ArrayPadding::name() const {
    return "ArrayPadding";
}

bool ArrayPadding::
    can_be_applied(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    if (!sdfg.exists(container_) || !sdfg.is_transient(container_) || rows_ < 1 || length_ < 1 || pitch_ <= length_) {
        return false;
    }
    auto declared = analysis::declaration(sdfg, container_);
    auto* pointer = declared ? dynamic_cast<const types::Pointer*>(&*declared) : nullptr;
    auto* element = pointer && pointer->has_pointee_type() ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                                                         : nullptr;
    if (!element) {
        return false;
    }
    auto uses = uses_of(sdfg, analysis_manager, container_);
    if (!uses || uses->first.empty() || uses->second.size() != 1) {
        return false;
    }
    auto size = sdfg::symbolic::mul(sdfg::symbolic::integer(rows_ * length_), types::get_type_size(*element, false));
    if (!sdfg::symbolic::eq(sdfg::symbolic::expand(uses->second.front().second->size()), sdfg::symbolic::expand(size))) {
        return false;
    }
    std::vector<int64_t> shape{rows_, length_};
    for (auto& access : uses->first) {
        auto ranges = ranges_around(*access.block);
        if (access.library) {
            auto layout = memory::operand_layout(*access.memlet, memory::OperandAccess::Any);
            auto moved = layout ? padded(*layout, shape, pitch_, ranges) : std::nullopt;
            if (!moved || !access.library->can_relocalize_operand(access.operand, *moved)) {
                return false;
            }
        } else if (!coordinates(access.memlet->subset().front(), shape, ranges)) {
            return false;
        }
    }
    return true;
}

void ArrayPadding::apply(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    auto uses = *uses_of(sdfg, analysis_manager, container_);
    std::vector<int64_t> shape{rows_, length_};
    for (auto& access : uses.first) {
        auto ranges = ranges_around(*access.block);
        if (access.library) {
            auto layout = *memory::operand_layout(*access.memlet, memory::OperandAccess::Any);
            access.library->relocalize_operand(access.operand, *padded(layout, shape, pitch_, ranges));
            continue;
        }
        auto coords = *coordinates(access.memlet->subset().front(), shape, ranges);
        access.memlet->set_subset({sdfg::symbolic::expand(sdfg::symbolic::add(sdfg::symbolic::mul(coords[0], sdfg::symbolic::integer(pitch_)), coords[1]))});
    }
    auto declared = analysis::declaration(sdfg, container_);
    auto& element = static_cast<const types::Pointer&>(*declared).pointee_type();
    // The allocation, a malloc of a constant size, which no substitution reaches, is made again.
    auto [block, malloc] = uses.second.front();
    auto& memlet = *block->dataflow().out_edges(*malloc).begin();
    auto& allocated = static_cast<data_flow::AccessNode&>(memlet.dst());
    auto type = memlet.base_type().clone();
    builder.remove_memlet(*block, memlet);
    builder.remove_node(*block, *malloc);
    auto& grown = builder.add_library_node<stdlib::MallocNode>(
        *block, DebugInfo(), sdfg::symbolic::mul(sdfg::symbolic::integer(rows_ * pitch_), types::get_type_size(element, false))
    );
    builder.add_computational_memlet(*block, grown, "_ret", allocated, {}, *type);
    sdfg.add_metadata(ROW_LENGTH + container_, std::to_string(length_));
    analysis_manager.invalidate_all();
}

void ArrayPadding::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = {{"container", container_}, {"rows", rows_}, {"length", length_}, {"pitch", pitch_}};
}

ArrayPadding ArrayPadding::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto& parameters = desc["parameters"];
    return ArrayPadding(
        parameters["container"].get<std::string>(),
        parameters["rows"].get<int64_t>(),
        parameters["length"].get<int64_t>(),
        parameters["pitch"].get<int64_t>()
    );
}

std::optional<int64_t> row_length(const Function& function, const std::string& container) {
    auto* length = function.metadata_if_exists(ROW_LENGTH + container);
    return length ? std::optional(std::stoll(*length)) : std::nullopt;
}

} // namespace docc::target::axelera::transformations
