#pragma once

namespace sdfg {
namespace plugins {
struct Context;
}

/// Register opt's built-in plugins and shared transformations once on a persistent context.
void register_opt_plugins(plugins::Context& context);

} // namespace sdfg
