#pragma once

#include <string>
#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/optimization_report/pass_report_consumer.h"
#include "sdfg/passes/pass.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg {
namespace einsum {

class EinsumDetectionPass : public passes::Pass {
public:
    virtual std::string name() override {
        return "EinsumDetectionPass";
    }

    virtual bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

/// Detect clusters without rewriting the graph, then materialize them for the existing node converters.
class EinsumClusterDetectionPass : public passes::Pass {
public:
    std::string name() override {
        return "EinsumClusterDetectionPass";
    }

    bool run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) override;
};

class EinsumConversion : public visitor::NonStoppingStructuredSDFGVisitor {
private:
    PassReportConsumer* report_;

public:
    EinsumConversion(
        builder::StructuredSDFGBuilder& builder,
        analysis::AnalysisManager& analysis_manager,
        PassReportConsumer* report = nullptr
    );

    static std::string name() {
        return "EinsumConversion";
    }

    virtual bool accept(structured_control_flow::Block& block) override;
};

typedef passes::VisitorPass<EinsumConversion> EinsumConversionPass;

class EinsumLower : public visitor::StructuredSDFGVisitor {
public:
    EinsumLower(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    static std::string name() {
        return "EinsumLower";
    }

    virtual bool accept(structured_control_flow::Block& block) override;
};

typedef passes::VisitorPass<EinsumLower> EinsumLowerPass;

/**
 * @brief Lifts the contractions of an SDFG into library nodes, as every frontend does before choosing their precision.
 *
 * Promotes tasklets into symbolic assignments, simplifies the dataflow (library nodes aside), lifts read-only clusters
 * into EinsumNodes (EinsumClusterDetectionPass) and converts those it can into BLAS nodes (EinsumConversionPass). Other
 * EinsumNodes remain.
 *
 * @return whether the SDFG changed
 */
bool lift_contractions(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

/**
 * @class EinsumExpansion
 * @brief Visitor that expands the EinsumNode with the legacy expand() method
 *
 * The Expansion visitor traverses the SDFG and expands library nodes that
 * have ImplementationType_NONE. After the first expand, it cuts its traversal,
 * requiring another run to get to further relevant nodes in the same block.
 *
 * This is a workaround for Einsum. The other MathNode.expand() impls have been migrated to a new pass with an API that
 * would allow splitting Blocks up as part of replacement, but in a generic way. Once the logic of EinsumNode to do this
 * has been integrated into that generic pass, EinsumNode can also be migrated and all expansions will have access
 * to the same logic.
 */
class EinsumExpansion : public visitor::StructuredSDFGVisitor {
public:
    /**
     * @brief Construct the expansion visitor
     * @param builder SDFG builder for creating new nodes
     * @param analysis_manager Analysis manager for querying properties
     */
    EinsumExpansion(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    /**
     * @brief Get the pass name
     * @return Name of the pass
     */
    static std::string name() {
        return "EinsumExpansion";
    };

    /**
     * @brief Visit a block and attempt to expand its library nodes
     * @param node Block to visit
     * @return True if any expansion occurred
     */
    bool accept(structured_control_flow::Block& node) override;
};

/**
 * @typedef EinsumExpansionPass
 * @brief Pass wrapper for the EinsumExpansion visitor
 */
typedef passes::VisitorPass<EinsumExpansion> EinsumExpansionPass;

} // namespace einsum
} // namespace sdfg
