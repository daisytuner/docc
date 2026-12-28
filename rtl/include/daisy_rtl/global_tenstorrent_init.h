#pragma once

#include <memory>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "daisy_rtl/tenstorrent_device_registry.h"

#ifndef DAISY_TT_DEVICE_IDX
#define DAISY_TT_DEVICE_IDX 0
#endif

namespace daisy::tenstorrent {

using TTDevice = tt::tt_metal::distributed::MeshDevice;

// Devices are kept in a process-wide registry in libdaisy_rtl, so all generated libraries share one handle per
// device, shared by Metalium kernels and TT-NN operations.
inline std::shared_ptr<void> daisy_create_tt_device(int physical_device_id) {
    std::shared_ptr<TTDevice> device = TTDevice::create_unit_mesh(physical_device_id);
    TTDevice* raw = device.get();
    return std::shared_ptr<void>(raw, [device = std::move(device)](void*) mutable {
        device->close();
        device.reset();
    });
}

inline TTDevice* daisy_get_tt_device(int device_id = 0) {
    return static_cast<TTDevice*>(
        registry::get_or_create_device(DAISY_TT_DEVICE_IDX + device_id, daisy_create_tt_device).get()
    );
}

inline bool daisy_force_close_tt_device(TTDevice* device) {
    // Dropping the released handle closes the device
    return registry::release_device(device) != nullptr;
}

} // namespace daisy::tenstorrent
