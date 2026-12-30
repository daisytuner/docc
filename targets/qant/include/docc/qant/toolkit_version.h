#pragma once

#include <compare>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace docc::qant {

/// Version of the Q.ANT Native Computing Toolkit, as defined by the
/// QANT_NATIVE_COMPUTING_TOOLKIT_{MAJOR,MINOR}_VERSION macros of its headers.
struct ToolkitVersion {
    int major;
    int minor;

    auto operator<=>(const ToolkitVersion&) const = default;

    std::string str() const;
};

/// Toolkit release docc-qant is developed and tested against.
inline constexpr ToolkitVersion SUPPORTED_TOOLKIT_VERSION{2, 5};

/// Environment variable overriding the detected toolkit version, e.g. `DOCC_QANT_TOOLKIT_VERSION=2.3`.
inline constexpr const char* TOOLKIT_VERSION_ENV = "DOCC_QANT_TOOLKIT_VERSION";

/// Reads the version macros from a qant_native_computing_toolkit_info.h header.
std::optional<ToolkitVersion> parse_toolkit_version(const std::filesystem::path& info_header);

/// Parses a "<major>.<minor>[.<patch>]" version string (the patch level is ignored).
std::optional<ToolkitVersion> parse_toolkit_version_string(std::string_view version);

/// Version of the toolkit headers the generated code is compiled against (looked up like g++ does: in
/// CPLUS_INCLUDE_PATH, CPATH, /usr/local/include, /usr/include/<multiarch> and /usr/include), or std::nullopt
/// if none is installed.
std::optional<ToolkitVersion> installed_toolkit_version();

/**
 * Version of the toolkit the generated code targets. In order of precedence:
 *   1. the TOOLKIT_VERSION_ENV environment variable, if set and non-empty,
 *   2. installed_toolkit_version(),
 *   3. SUPPORTED_TOOLKIT_VERSION, so compiling works without (or with a non-standard install of) the toolkit.
 *
 * @throws std::invalid_argument if TOOLKIT_VERSION_ENV is not a valid version string.
 */
ToolkitVersion resolve_toolkit_version();

/**
 * C type of the toolkit's `npu_id` parameters: `int32_t` since toolkit 2.5 (and if no toolkit is found), `uint32_t`
 * before.
 *
 * The `uint32_t` case only exists for the deprecated toolkit 2.3.
 */
std::string npu_id_type(const std::optional<ToolkitVersion>& version);

/// npu_id_type() of resolve_toolkit_version().
std::string npu_id_type();

/**
 * Deprecation notice for toolkit releases older than SUPPORTED_TOOLKIT_VERSION, std::nullopt otherwise.
 *
 * @deprecated Toolkit 2.3 is still supported for a transition period.
 */
std::optional<std::string> toolkit_deprecation_message(const ToolkitVersion& version);

/**
 * Prints toolkit_deprecation_message() for resolve_toolkit_version() to stderr, once per process.
 *
 * @deprecated Toolkit 2.3 is still supported for a transition period.
 */
void warn_if_deprecated_toolkit();

} // namespace docc::qant
