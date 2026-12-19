#include "sdfg/parallelization/transformations/copy_lifting.h"

#include "sdfg/parallelization/analysis/parallel_patterns.h"
#include "sdfg/serializer/json_serializer.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"

namespace sdfg {
namespace transformations {

CopyLifting::CopyLifting(structured_control_flow::Map& map) : map_(map) {
}

std::string CopyLifting::name() const {
    return "CopyLifting";
}

bool CopyLifting::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!dynamic_cast<structured_control_flow::Sequence*>(map_.get_parent())) {
        return false;
    }
    return analysis_manager.get<parallelization::ParallelPatterns>().copy(map_).has_value();
}

void CopyLifting::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto pattern = *analysis_manager.get<parallelization::ParallelPatterns>().copy(map_);
    auto& parent = static_cast<structured_control_flow::Sequence&>(*map_.get_parent());
    auto& block = builder.add_block_before(parent, map_, map_.debug_info());
    auto& node = builder.add_library_node<
        math::tensor::TensorCopyNode>(block, map_.debug_info(), pattern.source_layout, pattern.target_layout);
    types::Pointer pointer{types::Scalar(pattern.element)};
    // The copy writes through the pointer it is given, as Y.
    builder.add_computational_memlet(block, builder.add_access(block, pattern.source), node, "X", {}, pointer);
    builder.add_computational_memlet(block, builder.add_access(block, pattern.target), node, "Y", {}, pointer);
    builder.remove_child(parent, parent.index(map_));
    copy_ = static_cast<math::tensor::TensorCopyNode*>(&node);
    analysis_manager.invalidate_all();
}

void CopyLifting::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = nlohmann::json::object();
    serializer::JSONSerializer serializer(false);
    j["subgraph"] = nlohmann::json::object();
    j["subgraph"]["0"] = nlohmann::json::object();
    serializer.serialize_node(j["subgraph"]["0"], map_);
}

CopyLifting CopyLifting::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto map_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* map = dynamic_cast<structured_control_flow::Map*>(builder.find_element_by_id(map_id));
    if (!map) {
        throw InvalidTransformationDescriptionException("Map with ID " + std::to_string(map_id) + " not found.");
    }
    return CopyLifting(*map);
}

math::tensor::TensorCopyNode* CopyLifting::copy() const {
    return copy_;
}

} // namespace transformations
} // namespace sdfg
