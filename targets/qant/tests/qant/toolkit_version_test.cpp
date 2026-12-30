#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <type_traits>

#ifdef DOCC_QANT_TEST_TOOLKIT
#include <qant_native_computing_toolkit.h>
#endif

#include "docc/qant/toolkit_version.h"

using namespace docc::qant;

namespace {

template<typename R, typename NpuId, typename... Rest>
NpuId first_param(R (*)(NpuId, Rest...));

/// Sets TOOLKIT_VERSION_ENV for the lifetime of the guard, restoring the previous value afterwards.
class ScopedToolkitVersionEnv {
public:
    explicit ScopedToolkitVersionEnv(const char* value) {
        if (const char* old = std::getenv(TOOLKIT_VERSION_ENV)) {
            old_ = old;
        }
        if (value) {
            setenv(TOOLKIT_VERSION_ENV, value, 1);
        } else {
            unsetenv(TOOLKIT_VERSION_ENV);
        }
    }
    ~ScopedToolkitVersionEnv() {
        if (old_) {
            setenv(TOOLKIT_VERSION_ENV, old_->c_str(), 1);
        } else {
            unsetenv(TOOLKIT_VERSION_ENV);
        }
    }

private:
    std::optional<std::string> old_;
};

} // namespace

TEST(ToolkitVersionTest, ParseInfoHeader) {
    auto header = std::filesystem::temp_directory_path() / "docc_qant_toolkit_version_test_info.h";
    {
        std::ofstream out(header);
        out << "#ifndef QANT_NATIVE_COMPUTING_TOOLKIT_INFO_H\n"
            << "#define QANT_NATIVE_COMPUTING_TOOLKIT_INFO_H\n"
            << "#define QANT_NATIVE_COMPUTING_TOOLKIT_MAJOR_VERSION 2\n"
            << "#define QANT_NATIVE_COMPUTING_TOOLKIT_MINOR_VERSION 3\n"
            << "#endif\n";
    }
    auto version = parse_toolkit_version(header);
    std::filesystem::remove(header);

    ASSERT_TRUE(version.has_value());
    EXPECT_EQ(version->major, 2);
    EXPECT_EQ(version->minor, 3);
}

TEST(ToolkitVersionTest, ParseMissingHeader) {
    EXPECT_FALSE(parse_toolkit_version("/nonexistent/qant_native_computing_toolkit_info.h").has_value());
}

#ifdef DOCC_QANT_TEST_TOOLKIT
TEST(ToolkitVersionTest, InstalledVersionMatchesCompilerHeaders) {
    auto version = installed_toolkit_version();
    ASSERT_TRUE(version.has_value());
    EXPECT_EQ(version->major, QANT_NATIVE_COMPUTING_TOOLKIT_MAJOR_VERSION);
    EXPECT_EQ(version->minor, QANT_NATIVE_COMPUTING_TOOLKIT_MINOR_VERSION);
}
#endif

TEST(ToolkitVersionTest, ParseVersionString) {
    EXPECT_EQ(parse_toolkit_version_string("2.3"), (ToolkitVersion{2, 3}));
    EXPECT_EQ(parse_toolkit_version_string("2.5.1"), (ToolkitVersion{2, 5}));
    EXPECT_EQ(parse_toolkit_version_string("10.12"), (ToolkitVersion{10, 12}));
    for (const char* invalid : {"", "2", "2.", ".5", "2.5.1.0", "2.x", "v2.5", "2.5 ", "-2.5"}) {
        EXPECT_FALSE(parse_toolkit_version_string(invalid).has_value()) << invalid;
    }
}

TEST(ToolkitVersionTest, ResolvePrecedence) {
    {
        ScopedToolkitVersionEnv env("2.3.1");
        EXPECT_EQ(resolve_toolkit_version(), (ToolkitVersion{2, 3}));
        EXPECT_EQ(npu_id_type(), "uint32_t");
    }
    {
        ScopedToolkitVersionEnv env(nullptr);
        EXPECT_EQ(resolve_toolkit_version(), installed_toolkit_version().value_or(SUPPORTED_TOOLKIT_VERSION));
    }
    {
        ScopedToolkitVersionEnv env("");
        EXPECT_EQ(resolve_toolkit_version(), installed_toolkit_version().value_or(SUPPORTED_TOOLKIT_VERSION));
    }
}

TEST(ToolkitVersionTest, ResolveInvalidEnv) {
    ScopedToolkitVersionEnv env("2");
    EXPECT_THROW(resolve_toolkit_version(), std::invalid_argument);
}

TEST(ToolkitVersionTest, NpuIdType) {
    EXPECT_EQ(npu_id_type(ToolkitVersion{2, 3}), "uint32_t");
    EXPECT_EQ(npu_id_type(ToolkitVersion{2, 5}), "int32_t");
    EXPECT_EQ(npu_id_type(std::nullopt), "int32_t");
}

#ifdef DOCC_QANT_TEST_TOOLKIT
TEST(ToolkitVersionTest, NpuIdTypeMatchesToolkitSignature) {
    using NpuId = decltype(first_param(&qant_native_computing_toolkit::ai::relu_fprop));
    static_assert(std::is_same_v<NpuId, int32_t> || std::is_same_v<NpuId, uint32_t>);
    ScopedToolkitVersionEnv env(nullptr);
    EXPECT_EQ(npu_id_type(), std::is_signed_v<NpuId> ? "int32_t" : "uint32_t");
}
#endif

TEST(ToolkitVersionTest, DeprecationMessage) {
    auto message = toolkit_deprecation_message({2, 3});
    ASSERT_TRUE(message.has_value());
    EXPECT_NE(message->find("2.3 is deprecated"), std::string::npos);

    EXPECT_FALSE(toolkit_deprecation_message(SUPPORTED_TOOLKIT_VERSION).has_value());
    EXPECT_FALSE(toolkit_deprecation_message({2, 6}).has_value());
    EXPECT_FALSE(toolkit_deprecation_message({3, 0}).has_value());
}
