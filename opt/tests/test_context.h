#pragma once

#include "sdfg/opt/plugin.h"
#include "sdfg/plugins/plugins.h"

inline sdfg::plugins::Context& test_context() {
    static auto context = [] {
        auto result = sdfg::plugins::Context::global_context();
        sdfg::register_opt_plugins(result);
        return result;
    }();
    return context;
}
