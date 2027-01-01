#pragma once

#include <unordered_map>
#include <unordered_set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/assumptions_analysis.h"
#include "sdfg/analysis/users.h"
#include "sdfg/structured_sdfg.h"

namespace sdfg {
namespace memory {

class PointerDefinitions : public analysis::Analysis {
    friend class analysis::AnalysisManager;

private:
    structured_control_flow::Sequence& node_;
    std::unordered_map<std::string, std::unordered_map<users::User*, std::unordered_set<users::User*>>> results_;

public:
    PointerDefinitions(StructuredSDFG& sdfg);

    std::string name() const override {
        return "PointerDefinitions";
    }

    void run(analysis::AnalysisManager& analysis_manager) override;

    /****** Visitor API ******/

    void visit_block(
        users::Users& users,
        structured_control_flow::Block& block,
        std::unordered_set<users::User*>& undefined,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& open_definitions,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& closed_definitions
    );


    void visit_sequence(
        users::Users& users,
        structured_control_flow::Sequence& sequence,
        std::unordered_set<users::User*>& undefined,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& open_definitions,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& closed_definitions
    );

    void visit_if_else(
        users::Users& users,
        structured_control_flow::IfElse& if_loop,
        std::unordered_set<users::User*>& undefined,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& open_definitions,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& closed_definitions
    );

    void visit_for(
        users::Users& users,
        structured_control_flow::StructuredLoop& for_loop,
        std::unordered_set<users::User*>& undefined,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& open_definitions,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& closed_definitions
    );

    void visit_while(
        users::Users& users,
        structured_control_flow::While& while_loop,
        std::unordered_set<users::User*>& undefined,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& open_definitions,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& closed_definitions
    );

    void visit_return(
        users::Users& users,
        structured_control_flow::Return& return_statement,
        std::unordered_set<users::User*>& undefined,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& open_definitions,
        std::unordered_map<users::User*, std::unordered_set<users::User*>>& closed_definitions
    );

    std::unordered_set<users::User*> defines(users::User& move);

    std::unordered_map<users::User*, std::unordered_set<users::User*>> definitions(const std::string& container);

    std::unordered_map<users::User*, std::unordered_set<users::User*>> defined_by(const std::string& container);

    std::unordered_set<users::User*> defined_by(users::User& user);
};

} // namespace memory
} // namespace sdfg
