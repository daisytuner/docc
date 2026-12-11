#include "sdfg/opt/plugin.h"

#include "sdfg/code_motion/plugin.h"
#include "sdfg/einsum/einsum.h"
#include "sdfg/fp_math/plugin.h"
#include "sdfg/loops/plugin.h"
#include "sdfg/parallelization/parallelization.h"
#include "sdfg/reordering/reordering.h"
#include "sdfg/targets/cuda/plugin.h"
#include "sdfg/targets/memory/plugin.h"
#include "sdfg/targets/rocm/plugin.h"
#include "sdfg/tiles/plugin.h"
#include "sdfg/transformations/register_transformations.h"

namespace sdfg {

void register_opt_plugins(plugins::Context& context) {
    transformations::register_transformations(context);
    code_motion::register_code_motion_plugin(context);
    einsum::register_einsum_plugin(context);
    fp_math::register_fp_math_plugin(context);
    loops::register_loops_plugin(context);
    parallelization::register_parallelization_plugin(context);
    reordering::register_reordering_plugin(context);
    tiles::register_tiles_plugin(context);
    cuda::register_cuda_plugin(context);
    rocm::register_rocm_plugin(context);
    offloading::register_external_data_transfers_plugin(context);
}

} // namespace sdfg
