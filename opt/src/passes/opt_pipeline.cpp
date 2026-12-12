#include "sdfg/passes/pipeline.h"

#include "sdfg/code_motion/passes/common_branch_code_motion.h"
#include "sdfg/code_motion/passes/loop_invariant_code_motion.h"

namespace sdfg {
namespace passes {

Pipeline code_motion() {
    Pipeline p("CodeMotion");

    p.register_pass<code_motion::CommonBranchCodeMotion>();
    p.register_pass<code_motion::LoopInvariantCodeMotion>();

    return p;
};

} // namespace passes
} // namespace sdfg
