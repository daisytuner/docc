#pragma once

#include <stdexcept>
#include <string>

namespace docc::target::axelera::legality {

/// Rejects a program the target cannot compile with `<stage>: <what> is not supported`, @p stage naming the part of
/// the target that cannot, such as the AxScript code generator.
[[noreturn]] inline void unsupported(const std::string& what, const std::string& stage = "AxScript codegen") {
    throw std::runtime_error(stage + ": " + what + " is not supported");
}

} // namespace docc::target::axelera::legality
