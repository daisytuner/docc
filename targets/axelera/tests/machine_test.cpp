#include "docc/target/axelera/machine.h"

#include <gtest/gtest.h>
#include <sdfg/scheduling/sdfg/sdfg_schedule.h>

#include <cstdlib>
#include <optional>
#include <string>

#include "docc/target/axelera/options.h"

using namespace sdfg;
namespace axelera = docc::target::axelera;

namespace {

/// Sets DOCC_AXELERA_ARCH for the scope of a test, restoring it after.
class ArchEnvironment {
    std::optional<std::string> saved_;

public:
    explicit ArchEnvironment(const char* value) {
        if (const char* old = std::getenv("DOCC_AXELERA_ARCH")) {
            saved_ = old;
        }
        if (value) {
            setenv("DOCC_AXELERA_ARCH", value, 1);
        } else {
            unsetenv("DOCC_AXELERA_ARCH");
        }
    }

    ~ArchEnvironment() {
        if (saved_) {
            setenv("DOCC_AXELERA_ARCH", saved_->c_str(), 1);
        } else {
            unsetenv("DOCC_AXELERA_ARCH");
        }
    }
};

} // namespace

TEST(AxeleraMachineTest, ModelsMetisFourCoresWithAnL1EachUnderASharedL2) {
    // As alto's hardware specs of Metis (its HardwareGeneration.OMEGA) give them.
    auto& metis = axelera::metis();
    EXPECT_EQ(metis.alto_generation(), "omega");
    EXPECT_FALSE(metis.has_dpu_functions());
    EXPECT_EQ(metis.processor().target, "axelera");
    EXPECT_EQ(metis.processor().name, "axelera_metis");
    EXPECT_EQ(metis.cores(), 4);
    EXPECT_EQ(metis.l1_bytes(), int64_t{4} << 20);
    EXPECT_EQ(metis.l2_bytes(), (int64_t{32} << 20) - 1245184);
    EXPECT_EQ(metis.imc_bytes(), int64_t{1} << 20);
    EXPECT_EQ(metis.max_mvm_reduction(), 16384);
    EXPECT_THROW(metis.processor(8), std::invalid_argument);

    auto processor = metis.processor(4);
    EXPECT_EQ(processor.simd_lanes(), 64u);
    auto levels = sdfg::scheduling::levels_of(processor);
    ASSERT_EQ(levels.size(), 2u);
    EXPECT_EQ(levels[0].tier, "l2");
    EXPECT_TRUE(levels[0].owner.empty());
    EXPECT_EQ(levels[1].tier, "l1");
    EXPECT_EQ(levels[1].owner, "device");
    EXPECT_EQ(levels[1].processors, 4);
    EXPECT_EQ(levels[1].bytes, int64_t{4} << 20);
}

TEST(AxeleraMachineTest, PlansForTheCoresInUse) {
    // On one core, the schedule still distributes over its L1, not the L2.
    sdfg::scheduling::SDFGSchedule one;
    one.levels = sdfg::scheduling::levels_of(axelera::metis().processor(1));
    ASSERT_EQ(one.distributed(), 1u);
    EXPECT_EQ(one.levels[1].tier, "l1");
    EXPECT_EQ(one.levels[1].processors, 1);
    EXPECT_EQ(sdfg::scheduling::levels_of(axelera::metis().processor(2))[1].processors, 2);
    EXPECT_THROW(axelera::metis().processor(5), std::invalid_argument);
}

TEST(AxeleraMachineTest, DerivesTheMvmAndTheBudgetsFromTheCore) {
    // The MVM reduces over all IMC blocks stacked: 256 of 64 rows.
    EXPECT_EQ(axelera::metis().imc_blocks(), 256);
    for (auto* arch : axelera::arches()) {
        SCOPED_TRACE(arch->name());
        EXPECT_EQ(static_cast<size_t>(arch->processor().simd_lanes()), axelera::PWORD_LANES);
        EXPECT_EQ(arch->staging_budget(), int64_t{1} << 20);
        EXPECT_EQ(arch->transpose_budget(), int64_t{1} << 20);
    }
}

TEST(AxeleraMachineTest, ParsesTheNamesOfTheGenerations) {
    EXPECT_EQ(axelera::parse_arch("metis"), &axelera::metis());
    EXPECT_EQ(axelera::parse_arch("axelera:METIS"), &axelera::metis());
    EXPECT_EQ(axelera::parse_arch("omega"), nullptr);
    EXPECT_EQ(axelera::parse_arch(""), nullptr);
}

TEST(AxeleraMachineTest, SelectsTheGenerationByOptionThenEnvironmentElseMetis) {
    sdfg::Options defaults;
    {
        ArchEnvironment unset(nullptr);
        EXPECT_EQ(&axelera::arch(defaults), &axelera::metis());
    }
    {
        ArchEnvironment metis("Metis");
        EXPECT_EQ(&axelera::arch(defaults), &axelera::metis());
    }
    {
        // The option takes precedence over the environment.
        ArchEnvironment unknown("titania");
        EXPECT_THROW(axelera::arch(defaults), std::invalid_argument);
        sdfg::Options metis;
        metis.set(std::string(axelera::ARCH.key), std::string("metis"));
        EXPECT_EQ(&axelera::arch(metis), &axelera::metis());
    }
    sdfg::Options unknown;
    unknown.set(std::string(axelera::ARCH.key), std::string("omega"));
    EXPECT_THROW(axelera::arch(unknown), std::invalid_argument);
}

TEST(AxeleraMachineTest, AllowsAtMostTheCoresOfTheGeneration) {
    ArchEnvironment unset(nullptr);
    sdfg::Options options;
    EXPECT_EQ(axelera::num_cores(options), 4);
    options.set(std::string(axelera::NUM_CORES.key), int64_t{0});
    EXPECT_EQ(axelera::num_cores(options), 4);
    options.set(std::string(axelera::NUM_CORES.key), int64_t{2});
    EXPECT_EQ(axelera::num_cores(options), 2);
    options.set(std::string(axelera::NUM_CORES.key), int64_t{8});
    EXPECT_THROW(axelera::num_cores(options), std::invalid_argument);
    options.set(std::string(axelera::NUM_CORES.key), int64_t{-1});
    EXPECT_THROW(axelera::num_cores(options), std::invalid_argument);
}
