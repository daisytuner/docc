#include "sdfg/code_motion/passes/loop_invariant_code_motion.h"

#include "sdfg/code_motion/transformations/hoist_allocation.h"
#include "sdfg/code_motion/transformations/hoist_child.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/visitor/structured_sdfg_visitor.h"

namespace sdfg::code_motion {
namespace {

class HoistVisitor : public visitor::StructuredSDFGVisitor {
    bool hoist(structured_control_flow::StructuredLoop& loop) {
        auto& body = loop.root();
        for (size_t i = 0; i < body.size(); ++i) {
            auto& child = body.at(i);
            if (!dynamic_cast<structured_control_flow::Block*>(&child) &&
                !dynamic_cast<structured_control_flow::AssignmentBlock*>(&child)) {
                continue;
            }
            for (bool after : {false, true}) {
                transformations::HoistChild transform(loop, child, after);
                if (transform.can_be_applied(builder_, analysis_manager_)) {
                    transform.apply(builder_, analysis_manager_);
                    return true;
                }
            }
        }
        return false;
    }

public:
    using StructuredSDFGVisitor::StructuredSDFGVisitor;

    bool accept(structured_control_flow::For& loop) override {
        auto& body = loop.root();
        for (size_t i = 0; i < body.size(); ++i) {
            auto* allocation = dynamic_cast<structured_control_flow::Block*>(&body.at(i));
            if (!allocation) {
                continue;
            }
            auto container = stdlib::MallocNode::allocated(allocation->dataflow());
            if (container.empty()) {
                continue;
            }
            for (size_t j = i + 1; j < body.size(); ++j) {
                auto* release = dynamic_cast<structured_control_flow::Block*>(&body.at(j));
                if (!release || stdlib::FreeNode::released(release->dataflow()) != container) {
                    continue;
                }
                transformations::HoistAllocation transform(loop, *allocation, *release);
                if (transform.can_be_applied(builder_, analysis_manager_)) {
                    transform.apply(builder_, analysis_manager_);
                    return true;
                }
                break;
            }
        }
        return hoist(loop);
    }
    bool accept(structured_control_flow::Map& loop) override {
        return hoist(loop);
    }
};

} // namespace

bool LoopInvariantCodeMotion::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    bool changed = false;
    while (HoistVisitor(builder, analysis_manager).visit()) {
        changed = true;
    }
    return changed;
}

} // namespace sdfg::code_motion
