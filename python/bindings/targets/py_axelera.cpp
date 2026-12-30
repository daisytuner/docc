#include "py_axelera.h"

#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <string>

#include <sdfg/options.h>
#include <sdfg/structured_sdfg.h>

#include "docc/target/axelera/codegen/code_generator.h"
#include "docc/target/axelera/machine.h"

namespace {

template<typename T>
T& native(const py::object& object, const char* pointer) {
    return *reinterpret_cast<T*>(object.attr(pointer).cast<uintptr_t>());
}

/// The generation named @p name, or the one the environment selects without one.
const docc::target::axelera::Arch& generation(const std::optional<std::string>& name) {
    if (!name) {
        return docc::target::axelera::arch(sdfg::Options::empty());
    }
    auto* found = docc::target::axelera::parse_arch(*name);
    if (!found) {
        std::string known;
        for (auto* arch : docc::target::axelera::arches()) {
            known += (known.empty() ? "" : ", ") + arch->name();
        }
        throw py::value_error("Unknown Axelera architecture: " + *name + " (" + known + ")");
    }
    return *found;
}

} // namespace

void register_axelera(py::module& m) {
    auto axelera = m.def_submodule("axelera", "Axelera target");
    axelera.def(
        "to_axscript",
        [](const py::object& sdfg) {
            return docc::target::axelera::codegen::generate_axscript(
                native<sdfg::StructuredSDFG>(sdfg, "_ptr"), native<sdfg::Options>(sdfg, "_options_ptr")
            );
        },
        py::arg("sdfg"),
        "Generate the AxScript module of a docc StructuredSDFG scheduled for the axelera target"
    );
    axelera.def(
        "arch",
        []() {
            return docc::target::axelera::arch(sdfg::Options::empty()).name();
        },
        "The generation of AI processors compiled for without the option axelera.arch: DOCC_AXELERA_ARCH, else metis"
    );
    axelera.def(
        "cores",
        [](const std::optional<std::string>& name) {
            return generation(name).cores();
        },
        py::arg("arch") = py::none(),
        "AI cores of the generation @p arch (see arch() by default)"
    );
    axelera.def(
        "l1_bytes",
        [](const std::optional<std::string>& name) {
            return generation(name).l1_bytes();
        },
        py::arg("arch") = py::none(),
        "Bytes of L1 per AI core of the generation @p arch (see arch() by default), by the target's processor model"
    );
    axelera.def(
        "l2_bytes",
        [](const std::optional<std::string>& name) {
            return generation(name).l2_bytes();
        },
        py::arg("arch") = py::none(),
        "Bytes of L2 the AI cores of the generation @p arch (see arch() by default) share, less what alto reserves for "
        "itself, by the target's processor model"
    );
}
