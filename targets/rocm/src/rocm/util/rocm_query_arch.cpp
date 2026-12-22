#include "docc/target/rocm/util/rocm_query_arch.h"

#include <cstdlib>
#include <iostream>

#include "sdfg/targets/rocm/rocm_arch.h"

namespace docc::util {

std::optional<std::string> rocm_select_offload_arch() {
    const char* arch_env = std::getenv("DOCC_ROCM_ARCH");
    if (arch_env && *arch_env) {
        return std::string(arch_env);
    }

    const auto& devs = sdfg::rocm::query_rocm_devices();
    if (devs.empty()) {
        return std::nullopt;
    }
    const auto& first = devs.front();
    std::cerr << "[DOCC] Compiling ROCM for " << first.gfx_name << " of "
              << (first.device_names.empty() ? "unidentified GPU" : first.device_names.front()) << std::endl;
    return first.gfx_name;
}

} // namespace docc::util
