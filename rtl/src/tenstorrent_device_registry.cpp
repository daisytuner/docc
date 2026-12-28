#include "daisy_rtl/tenstorrent_device_registry.h"

#include <cstdlib>
#include <map>
#include <mutex>

namespace daisy::tenstorrent::registry {

namespace {

std::mutex& registry_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<int, std::shared_ptr<void>>& devices() {
    static auto* map = new std::map<int, std::shared_ptr<void>>(); // never destructed; emptied by close_all_devices
    return *map;
}

} // namespace

std::shared_ptr<void> get_or_create_device(int physical_device_id, DeviceFactory create) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto& device = devices()[physical_device_id];
    if (!device) {
        device = create(physical_device_id);
        // Registered after tt-metal created its global state, so this runs before that state is destructed
        static bool close_at_exit = (std::atexit(close_all_devices), true);
        (void) close_at_exit;
    }
    return device;
}

std::shared_ptr<void> release_device(const void* device) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto& map = devices();
    for (auto it = map.begin(); it != map.end(); ++it) {
        if (it->second.get() == device) {
            auto owned = std::move(it->second);
            map.erase(it);
            return owned;
        }
    }
    return nullptr;
}

void close_all_devices() {
    std::map<int, std::shared_ptr<void>> to_close;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        to_close.swap(devices());
    }
    // to_close goes out of scope here, which destroys and thereby closes the devices outside the lock
}

} // namespace daisy::tenstorrent::registry
