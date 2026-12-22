#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "sdfg/analysis/analysis.h"
#include "sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h"
#include "sdfg/structured_control_flow/map.h"

namespace sdfg::parallelization {

using NeighborhoodOffset = std::vector<int64_t>;

struct NeighborhoodReads {
    std::set<NeighborhoodOffset> offsets;
    NeighborhoodOffset lower_halo;
    NeighborhoodOffset upper_halo;
};

struct StencilNeighborhood {
    std::vector<const structured_control_flow::Map*> axes;
    data_flow::Subset output_index;
    std::set<std::string> outputs;
    std::map<std::string, NeighborhoodReads> inputs;
};

/**
 * A nest of maps that only copies: each iteration assigns one element of `source` to one element of `target`, of the
 * same type and without converting it, and writes a different element of `target` than every other iteration. The
 * layouts give the elements over the nest's maps, outermost first (row-major, as math::tensor::TensorLayout): their
 * shape is the maps' iteration counts, and their offsets may use symbols the nest does not write, such as indices
 * loaded before it or counters of loops around it.
 */
struct CopyPattern {
    std::vector<const structured_control_flow::Map*> axes;
    std::string source;
    std::string target;
    math::tensor::TensorLayout source_layout;
    math::tensor::TensorLayout target_layout;
    types::PrimitiveType element;
};

class ParallelPatterns : public analysis::Analysis {
private:
    analysis::AnalysisManager* analysis_manager_ = nullptr;
    std::unordered_map<const structured_control_flow::Map*, std::optional<StencilNeighborhood>> neighborhoods_;
    std::unordered_map<const structured_control_flow::Map*, std::optional<CopyPattern>> copies_;

    std::optional<StencilNeighborhood> detect(structured_control_flow::Map& map);
    std::optional<CopyPattern> detect_copy(structured_control_flow::Map& map);

public:
    explicit ParallelPatterns(StructuredSDFG& sdfg);

    std::string name() const override {
        return "ParallelPatterns";
    }

    void run(analysis::AnalysisManager& analysis_manager) override;

    const std::optional<StencilNeighborhood>& stencil(structured_control_flow::Map& map);

    /// The copy the nest headed by @p map makes, if it only copies (see CopyPattern).
    const std::optional<CopyPattern>& copy(structured_control_flow::Map& map);
};

} // namespace sdfg::parallelization
