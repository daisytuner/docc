#pragma once

#include <pybind11/pybind11.h>

namespace py = pybind11;

// Adds the submodule `axelera` of the Axelera target (docc.axelera reads it): AxScript generation and the processor
// models of its generations.
void register_axelera(py::module& m);
