#pragma once

#include <memory>
#include <string>
#include <unordered_set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/structured_data_flow_analysis.h"

namespace sdfg {
namespace memory {

/**
 * @brief Which containers may hold a value that is read later, before and after each node
 *
 * A container is live at a point if a path from it reads the container before writing all of it. Reads are those of
 * AccessAnalysis, and those of loop headers and branch conditions. A write kills a container only if it surely writes
 * every element: a scalar written without being read, or an array a library node writes whole through a bare base
 * pointer (its pointer metadata writes every element of a dense layout spanning the array). Arguments and externals
 * are live at the exit, and a container whose pointer escapes, is overwritten or captured (PointerUse::aliased) is
 * live everywhere: its memory may be read under another name.
 *
 * Any change invalidates the analysis.
 */
class Liveness : public analysis::Analysis {
public:
    struct State : analysis::BackwardDataFlowState<std::unordered_set<std::string>> {
        std::unordered_set<std::string> gens;
        std::unordered_set<std::string> kills;

        void transfer(ExposedType& exposed) const override;

        static ExposedType empty_in() {
            return {};
        }
        static void join(ExposedType& into, const ExposedType& other) {
            into.insert(other.begin(), other.end());
        }
        static bool equal(const ExposedType& a, const ExposedType& b) {
            return a == b;
        }
    };

private:
    class Solver;

    std::unique_ptr<Solver> solver_;
    std::unordered_set<std::string> aliased_;

protected:
    void run(analysis::AnalysisManager& analysis_manager) override;

public:
    Liveness(StructuredSDFG& sdfg);
    ~Liveness() override;

    std::string name() const override {
        return "Liveness";
    }

    /// Whether @p container may be read, before it is written whole, after @p node.
    bool live_after(const structured_control_flow::ControlFlowNode& node, const std::string& container) const;

    /// Whether @p container may be read, before it is written whole, from @p node on.
    bool live_before(const structured_control_flow::ControlFlowNode& node, const std::string& container) const;
};

} // namespace memory
} // namespace sdfg
