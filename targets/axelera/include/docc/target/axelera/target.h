#pragma once

#include <sdfg/plugins/plugins.h>
#include <sdfg/plugins/targets.h>

namespace docc::target::axelera {

/// The "axelera" target register_plugin registers, e.g. for its precision outside a context: its expansion, scheduling
/// (scheduling::SDFGScheduler, scheduling::LoopScheduler) and AxScript codegen.
DoccTarget& target();

/// Registers the "axelera" target: its loop scheduler and the datapath dispatcher of the axscript codegen.
void register_plugin(sdfg::plugins::Context& context);

} // namespace docc::target::axelera
