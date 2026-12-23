#include "docc/target/axelera/analysis/stencils.h"
#include <sdfg/symbolic/polynomials.h>
#include "docc/target/axelera/analysis/programs.h"

#include <algorithm>
#include <limits>
#include <set>

#include <sdfg/analysis/users.h>
#include <sdfg/data_flow/library_node.h>
#include <sdfg/parallelization/analysis/parallel_patterns.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::analysis {

bool is_stencil(const structured_control_flow::StructuredLoop& loop) {
    auto& schedule = loop.schedule_type();
    return ScheduleType_Axelera::is(schedule, Level::Core) && schedule.properties().contains("stencil");
}

} // namespace docc::target::axelera::analysis
