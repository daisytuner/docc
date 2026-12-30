#include "docc/qant/toolkit_version.h"

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace docc::qant {

namespace fs = std::filesystem;

namespace {

std::vector<fs::path> toolkit_include_dirs() {
    std::vector<fs::path> dirs;
    for (const char* var : {"CPLUS_INCLUDE_PATH", "CPATH"}) {
        const char* value = std::getenv(var);
        if (value == nullptr) {
            continue;
        }
        std::stringstream entries(value);
        std::string dir;
        while (std::getline(entries, dir, ':')) {
            if (!dir.empty()) {
                dirs.emplace_back(dir);
            }
        }
    }
    dirs.emplace_back("/usr/local/include");
    // Debian/Ubuntu multiarch dir, where the toolkit .deb installs its headers
#if defined(__x86_64__)
    dirs.emplace_back("/usr/include/x86_64-linux-gnu");
#elif defined(__aarch64__)
    dirs.emplace_back("/usr/include/aarch64-linux-gnu");
#endif
    dirs.emplace_back("/usr/include");
    return dirs;
}

} // namespace

std::string ToolkitVersion::str() const { return std::to_string(this->major) + "." + std::to_string(this->minor); }

std::optional<ToolkitVersion> parse_toolkit_version(const fs::path& info_header) {
    std::ifstream in(info_header);
    std::optional<int> major, minor;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream tokens(line);
        std::string directive, name;
        int value;
        if (!(tokens >> directive >> name >> value) || directive != "#define") {
            continue;
        }
        if (name == "QANT_NATIVE_COMPUTING_TOOLKIT_MAJOR_VERSION") {
            major = value;
        } else if (name == "QANT_NATIVE_COMPUTING_TOOLKIT_MINOR_VERSION") {
            minor = value;
        }
    }
    if (!major || !minor) {
        return std::nullopt;
    }
    return ToolkitVersion{*major, *minor};
}

std::optional<ToolkitVersion> installed_toolkit_version() {
    for (const auto& dir : toolkit_include_dirs()) {
        auto header = dir / "qant_native_computing_toolkit_info.h";
        if (fs::exists(header)) {
            return parse_toolkit_version(header);
        }
    }
    return std::nullopt;
}

std::optional<ToolkitVersion> parse_toolkit_version_string(std::string_view version) {
    // <major>.<minor>[.<patch>]
    std::vector<int> parts;
    const char* it = version.data();
    const char* end = version.data() + version.size();
    while (true) {
        int value;
        auto [next, ec] = std::from_chars(it, end, value);
        if (ec != std::errc() || value < 0) {
            return std::nullopt;
        }
        parts.push_back(value);
        if (next == end) {
            break;
        }
        if (*next != '.') {
            return std::nullopt;
        }
        it = next + 1;
    }
    if (parts.size() < 2 || parts.size() > 3) {
        return std::nullopt;
    }
    return ToolkitVersion{parts[0], parts[1]};
}

ToolkitVersion resolve_toolkit_version() {
    const char* env = std::getenv(TOOLKIT_VERSION_ENV);
    if (env != nullptr && *env != '\0') {
        if (auto version = parse_toolkit_version_string(env)) {
            return *version;
        }
        throw std::invalid_argument(
            "docc-qant: invalid Q.ANT Native Computing Toolkit version '" + std::string(env) + "' in " +
            TOOLKIT_VERSION_ENV + ", expected <major>.<minor>[.<patch>]"
        );
    }
    return installed_toolkit_version().value_or(SUPPORTED_TOOLKIT_VERSION);
}

std::string npu_id_type(const std::optional<ToolkitVersion>& version) {
    if (version && *version < ToolkitVersion{2, 5}) {
        return "uint32_t";
    }
    return "int32_t";
}

std::string npu_id_type() { return npu_id_type(resolve_toolkit_version()); }

std::optional<std::string> toolkit_deprecation_message(const ToolkitVersion& version) {
    if (version >= SUPPORTED_TOOLKIT_VERSION) {
        return std::nullopt;
    }
    return "Q.ANT Native Computing Toolkit " + version.str() +
           " is deprecated. Please upgrade to " +
           SUPPORTED_TOOLKIT_VERSION.str();
}

void warn_if_deprecated_toolkit() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (auto message = toolkit_deprecation_message(resolve_toolkit_version())) {
            std::cerr << "docc-qant: warning: " << *message << std::endl;
        }
    });
}

} // namespace docc::qant
