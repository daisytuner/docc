#include <gtest/gtest.h>

#include "sdfg/targets/rocm/rocm_arch.h"

namespace sdfg::gpu::rocm {

namespace {

// `rocm-smi --showproductname --json` output of a two-MI210 node.
constexpr const char* ROCM_SMI_2X_MI210 = R"({
  "card0": {"Card Series": "AMD Instinct MI210", "Card Model": "0x740f",
            "Card Vendor": "Advanced Micro Devices, Inc. [AMD/ATI]", "Card SKU": "D67301V",
            "Node ID": "2", "GFX Version": "gfx90a"},
  "card1": {"Card Series": "AMD Instinct MI210", "Card Model": "0x740f",
            "Card Vendor": "Advanced Micro Devices, Inc. [AMD/ATI]", "Card SKU": "D67301V",
            "Node ID": "3", "GFX Version": "gfx90a"}
})";

// Abridged `rocminfo` output: one CPU agent, one GPU agent with a feature-suffixed ISA name.
constexpr const char* ROCMINFO_MI300X = R"(
ROCk module is loaded
=====================
HSA System Attributes
=====================
Runtime Version:         1.14
==========
HSA Agents
==========
*******
Agent 1
*******
  Name:                    AMD EPYC 9654 96-Core Processor
  Marketing Name:          AMD EPYC 9654 96-Core Processor
  Vendor Name:             CPU
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx942
  Marketing Name:          AMD Instinct MI300X
  Vendor Name:             AMD
  Device Type:             GPU
  Wavefront Size:          64(0x40)
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-
*** Done ***
)";

} // namespace

TEST(RocmDeviceQueryTest, RocmSmiDedupesCardsSharingAGfxTarget) {
    auto devices = detail::parse_rocm_smi(ROCM_SMI_2X_MI210);

    ASSERT_EQ(devices.size(), 1);
    EXPECT_EQ(devices[0].gfx_name, "gfx90a");
    EXPECT_EQ(devices[0].wavefront_size, 64);
    ASSERT_EQ(devices[0].device_names.size(), 1);
    EXPECT_EQ(devices[0].device_names[0], "AMD Instinct MI210");
    EXPECT_EQ(rocm_arch_for_device(devices[0]), &ROCM_ARCH_GFX90A);
}

TEST(RocmDeviceQueryTest, RocmSmiMixedCardsAreOrderedByGfxName) {
    const std::string report = R"({
        "card0": {"Card Series": "AMD Instinct MI300X", "GFX Version": "gfx942"},
        "card1": {"Card Series": "AMD Radeon RX 9070 XT", "GFX Version": "gfx1201"}
    })";
    auto devices = detail::parse_rocm_smi(report);

    ASSERT_EQ(devices.size(), 2);
    EXPECT_EQ(devices[0].gfx_name, "gfx1201");
    EXPECT_EQ(devices[0].wavefront_size, 32);
    EXPECT_EQ(devices[0].device_names, std::vector<std::string>{"AMD Radeon RX 9070 XT"});
    EXPECT_EQ(devices[1].gfx_name, "gfx942");
    EXPECT_EQ(devices[1].wavefront_size, 64);
    EXPECT_EQ(devices[1].device_names, std::vector<std::string>{"AMD Instinct MI300X"});
}

TEST(RocmDeviceQueryTest, RocmSmiFallsBackToGfxNameWithoutCardSeries) {
    const std::string report = R"({"card0": {"Card Series": "N/A", "GFX Version": "gfx1100"}})";
    auto devices = detail::parse_rocm_smi(report);

    ASSERT_EQ(devices.size(), 1);
    EXPECT_EQ(devices[0].device_names, std::vector<std::string>{"gfx1100"});
    // Unknown target: synthesised arch without MMA support.
    const RocmArch* arch = rocm_arch_for_device(devices[0]);
    ASSERT_NE(arch, nullptr);
    EXPECT_EQ(arch->name(), "gfx1100");
    EXPECT_EQ(arch->per_cu_threads(), 32);
    EXPECT_EQ(arch->mma_support(), nullptr);
}

TEST(RocmDeviceQueryTest, RocmSmiIgnoresCardsWithoutGfxVersion) {
    const std::string report = R"({
        "card0": {"Card Series": "AMD Instinct MI210", "GFX Version": "N/A"},
        "card1": {"Card Series": "AMD Instinct MI100"}
    })";
    EXPECT_TRUE(detail::parse_rocm_smi(report).empty());
}

TEST(RocmDeviceQueryTest, RocmSmiHandlesEmptyAndUnrelatedOutput) {
    EXPECT_TRUE(detail::parse_rocm_smi("").empty());
    EXPECT_TRUE(detail::parse_rocm_smi("rocm-smi: command not found\n").empty());
    EXPECT_TRUE(detail::parse_rocm_smi(R"({"card0": "gfx90a"})").empty());
    EXPECT_TRUE(detail::parse_rocm_smi(R"(["gfx90a"])").empty());
}

TEST(RocmDeviceQueryTest, RocminfoKeepsGpuAgentsAndAgentLevelName) {
    auto devices = detail::parse_rocminfo(ROCMINFO_MI300X);

    ASSERT_EQ(devices.size(), 1);
    EXPECT_EQ(devices[0].gfx_name, "gfx942");
    EXPECT_EQ(devices[0].wavefront_size, 64);
    EXPECT_EQ(devices[0].device_names, std::vector<std::string>{"AMD Instinct MI300X"});
    EXPECT_EQ(rocm_arch_for_device(devices[0]), &ROCM_ARCH_GFX942);
}

TEST(RocmDeviceQueryTest, RocminfoHandlesEmptyOutput) {
    EXPECT_TRUE(detail::parse_rocminfo("").empty());
}

} // namespace sdfg::gpu::rocm
