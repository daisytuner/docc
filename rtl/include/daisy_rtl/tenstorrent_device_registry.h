#pragma once

#include <memory>

namespace daisy::tenstorrent::registry {

// Process-wide registry of Tenstorrent devices opened by generated code, keyed by physical device id.
// It lives in libdaisy_rtl so that all generated libraries share one handle per device, even when they are loaded
// with RTLD_LOCAL. Devices are type-erased so that libdaisy_rtl does not depend on tt-metal; the stored shared_ptr
// owns the device and closes it on destruction.

using DeviceFactory = std::shared_ptr<void> (*)(int physical_device_id);

// Returns the registered device, creating it with `create` if none is registered.
// All remaining devices are closed at process exit.
std::shared_ptr<void> get_or_create_device(int physical_device_id, DeviceFactory create);

// Removes `device` from the registry and returns its owning handle, or nullptr if it is not registered.
std::shared_ptr<void> release_device(const void* device);

// Destroys all registered devices.
void close_all_devices();

} // namespace daisy::tenstorrent::registry
