#pragma once

#include <optional>
#include <string>

namespace docc::util {

/// Selects the ROCm offload arch (gfx target, e.g. "gfx90a") to compile for: the DOCC_ROCM_ARCH env var if set,
/// otherwise the first device reported by sdfg::gpu::rocm::query_rocm_devices() (rocm-smi, falling back to rocminfo).
/// Returns std::nullopt if neither yields an arch.
std::optional<std::string> rocm_select_offload_arch();

} // namespace docc::util
