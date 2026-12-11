#include "sdfg/code_motion/code_motion.h"

#include "sdfg/code_motion/passes/common_branch_code_motion.h"
#include "sdfg/code_motion/passes/loop_invariant_code_motion.h"

namespace sdfg::code_motion {

passes::Pipeline pipeline() {
    passes::Pipeline p("CodeMotion");

    p.register_pass<CommonBranchCodeMotion>();
    p.register_pass<LoopInvariantCodeMotion>();

    return p;
}

} // namespace sdfg::code_motion
