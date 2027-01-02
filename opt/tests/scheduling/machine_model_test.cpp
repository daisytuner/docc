#include "sdfg/scheduling/machine_model/machine_model.h"
#include "sdfg/scheduling/sdfg/sdfg_schedule.h"

#include <gtest/gtest.h>

#include <stdexcept>

using namespace sdfg;
using scheduling::machine_model::MachineModel;

namespace {

/// Four cores, each owning an L1 and an IMC dedicated to its MVM, sharing an L2, with a calibration docc ignores.
const char* FOUR_CORES = R"({
    "version": 2,
    "name": "chip",
    "target": "accelerator",
    "topology": {
        "concurrency": [{"name": "device", "width": 4}, {"name": "simd", "width": 64, "aligned": true}],
        "memories": [
            {"name": "imc", "size_bytes": 1024, "owner": "device", "scratchpad": true, "dedicated": "mvm"},
            {"name": "l1", "size_bytes": 4096, "owner": "device", "scratchpad": true},
            {"name": "l2", "size_bytes": 65536, "scratchpad": true},
            {"name": "dram", "level": true}
        ],
        "contraction_units": [{
            "name": "mvm", "owner": "device", "einsum": "mk,kn->mn",
            "precisions": [{"input": "int8", "accumulator": "int32", "output": "int32"}],
            "shapes": [{"k": 64, "n": 64}],
            "operands": [{"tier": "l1"}, {"tier": "imc", "stationary": true}, {"tier": "l1"}]
        }]
    },
    "calibration": {"compute": {"int8": {"peak_flop": 1e12, "pipe": "mvm"}}, "launch_overhead": 7.3},
    "metrics": {}
})";

} // namespace

TEST(MachineModelTest, ReadsTheTopologyOfAProcessorFile) {
    auto model = MachineModel::from_json(FOUR_CORES);
    EXPECT_EQ(model.name, "chip");
    EXPECT_EQ(model.target, "accelerator");
    EXPECT_EQ(model.simd_lanes(), 64u);
    // Its lanes stream aligned vectors only.
    EXPECT_EQ(model.simd_alignment(), 64u);
    ASSERT_NE(model.contraction_unit("mvm"), nullptr);
    EXPECT_EQ(model.scratchpads().size(), 3u);

    // The levels leave out the MVM's IMC; the L1 has a copy per core.
    auto levels = scheduling::levels_of(model);
    ASSERT_EQ(levels.size(), 2u);
    EXPECT_EQ(levels[0].tier, "l2");
    EXPECT_TRUE(levels[0].owner.empty());
    EXPECT_EQ(levels[1].tier, "l1");
    EXPECT_EQ(levels[1].owner, "device");
    EXPECT_EQ(levels[1].processors, 4);

    EXPECT_EQ(MachineModel::from_json(model.to_json()).to_json(), model.to_json());
}

TEST(MachineModelTest, VectorsStartAnywhereUnlessTheLanesAreAligned) {
    auto json = nlohmann::json::parse(FOUR_CORES);
    json["topology"]["concurrency"][1].erase("aligned");
    EXPECT_EQ(MachineModel::from_json(json.dump()).simd_alignment(), 1u);
}

TEST(MachineModelTest, RejectsFilesWithoutAValidTopology) {
    // A v1 file has no topology object.
    EXPECT_THROW(MachineModel::from_json(R"({"name": "old", "memory": {"levels": []}})"), std::runtime_error);
    auto json = nlohmann::json::parse(FOUR_CORES);
    json["topology"]["memories"][1]["owner"] = "cluster";
    EXPECT_THROW(MachineModel::from_json(json.dump()), std::runtime_error);
}
