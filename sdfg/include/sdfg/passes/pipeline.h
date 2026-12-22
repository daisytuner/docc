#pragma once

#include "sdfg/passes/dataflow/byte_reference_elimination.h"
#include "sdfg/passes/dataflow/constant_propagation.h"
#include "sdfg/passes/dataflow/dead_data_elimination.h"
#include "sdfg/passes/dataflow/dead_reference_elimination.h"
#include "sdfg/passes/dataflow/reference_propagation.h"
#include "sdfg/passes/dataflow/trivial_array_elimination.h"
#include "sdfg/passes/dataflow/type_inference.h"
#include "sdfg/passes/debug_info_propagation.h"
#include "sdfg/passes/pass.h"
#include "sdfg/passes/structured_control_flow/block_fusion.h"
#include "sdfg/passes/structured_control_flow/common_assignment_elimination.h"
#include "sdfg/passes/structured_control_flow/condition_elimination.h"
#include "sdfg/passes/structured_control_flow/dead_cfg_elimination.h"
#include "sdfg/passes/structured_control_flow/sequence_fusion.h"
#include "sdfg/passes/symbolic/symbol_evolution.h"
#include "sdfg/passes/symbolic/symbol_propagation.h"

namespace sdfg {
namespace passes {

class Pipeline : public Pass {
private:
    std::vector<std::unique_ptr<Pass>> passes_;
    std::string name_;
    bool debug_logging_ = false;

public:
    Pipeline(const std::string& name);

    void set_debug_logging(bool enable);

    virtual std::string name();

    size_t size() const;

    virtual bool run(builder::SDFGBuilder& builder);

    virtual bool run(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager);

    template<class T, typename... Args>
    void register_pass(Args&&... args) {
        this->passes_.push_back(std::make_unique<T>(std::forward<Args>(args)...));
    };

    static Pipeline dataflow_simplification(bool block_fusion_ignor_libnodes = false);

    static Pipeline symbolic_simplification();

    static Pipeline dead_code_elimination();

    static Pipeline expression_combine();

    /**
     * @brief Combines reference chains into the memlets that use them (reference propagation and elimination), then
     * fills opaque pointers nested in memlet base types (TypeInferencePass).
     */
    static Pipeline memlet_combine();

    static Pipeline controlflow_simplification();

    static Pipeline constant_elimination();
};

} // namespace passes
} // namespace sdfg
