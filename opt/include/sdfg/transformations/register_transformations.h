#pragma once

namespace sdfg::plugins {
struct Context;
}

namespace sdfg::transformations {

void register_transformations(plugins::Context& context);

} // namespace sdfg::transformations
