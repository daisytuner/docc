#pragma once

#include <cstdlib>
#include <memory>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <unordered_map>

#ifndef DAISY_TT_DEVICE_IDX
#define DAISY_TT_DEVICE_IDX 0
#endif

namespace daisy::tenstorrent {

using TTDevice = tt::tt_metal::distributed::MeshDevice;

// Devices opened by generated code, by logical id. One process-wide handle per device, shared by Metalium kernels
// and TT-NN operations.
__attribute__((weak)) std::unordered_map<int, std::shared_ptr<TTDevice>> __daisy_global_tt_devices;

__attribute__((weak)) void daisy_force_close_all_tt_devices() {
    for (auto& [id, device] : __daisy_global_tt_devices) {
        if (device) {
            device->close();
        }
    }
    __daisy_global_tt_devices.clear();
}

__attribute__((weak)) TTDevice* daisy_get_tt_device(int device_id = 0) {
    auto& device = __daisy_global_tt_devices[device_id];
    if (!device) {
        device = TTDevice::create_unit_mesh(DAISY_TT_DEVICE_IDX + device_id);
        // Registered after tt-metal created its global state, so this runs before that state is destructed
        static bool close_at_exit = (std::atexit(daisy_force_close_all_tt_devices), true);
        (void) close_at_exit;
    }
    return device.get();
}

__attribute__((weak)) bool daisy_force_close_tt_device(TTDevice* device) {
    for (auto it = __daisy_global_tt_devices.begin(); it != __daisy_global_tt_devices.end(); ++it) {
        if (it->second.get() == device) {
            device->close();
            __daisy_global_tt_devices.erase(it);
            return true;
        }
    }
    return false;
}

} // namespace daisy::tenstorrent
