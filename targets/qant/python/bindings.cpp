#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "docc/qant/plugin.h"
#include "docc/qant/toolkit_version.h"

PYBIND11_MODULE(_qant, m) {
    m.def("_register_plugin", []() {
        auto address = pybind11::module_::import("docc.sdfg").attr("_plugin_context")().cast<uintptr_t>();
        docc::qant::register_plugin(*reinterpret_cast<sdfg::plugins::Context*>(address));
    });
    m.def("toolkit_version", []() {
        auto version = docc::qant::resolve_toolkit_version();
        return std::make_pair(version.major, version.minor);
    });
}
