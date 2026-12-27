#pragma once

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/math/tensor/concat_node.h"

namespace sdfg {
namespace gpu {

bool expand_concat_separately(
    builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager, math::tensor::ConcatNode& node
);

} // namespace gpu
} // namespace sdfg
