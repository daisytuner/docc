#include "sdfg/scheduling/sdfg/sdfg_schedule.h"

#include <gtest/gtest.h>

#include "sdfg/builder/structured_sdfg_builder.h"

using namespace sdfg;
using scheduling::SDFGSchedule;
using scheduling::Subgraph;
using scheduling::SubgraphLevel;

namespace {

/// Two levels, a shared L2 and an L1 each of four cores owns, and one subgraph splitting the rows of c over the cores.
SDFGSchedule two_levels() {
    SDFGSchedule schedule;
    schedule.scheduler = "test";
    schedule.processor = "chip";
    schedule.levels = {{"l2", "", 1, 1 << 25}, {"l1", "device", 4, 1 << 22}};
    SubgraphLevel part;
    part.level = 1;
    part.splits = {{"c", {4, 1}}};
    part.tiles = {{"c", {64, 128}}, {"a", {64, 256}}};
    part.resident = {"t"};
    part.properties = {{"variables", {{"i", 4}}}};
    part.bytes = 1024;
    schedule.subgraphs.push_back(
        Subgraph{{3, 7}, {"c"}, {part}, {{"mvm", {{"a", "l1", false}, {"b", "imc", true}, {"c", "l1", false}}}}}
    );
    schedule.aliases = {{"c_split", "c"}};
    schedule.placement = {{"h", "l2"}};
    schedule.bytes = 1024;
    return schedule;
}

} // namespace

TEST(SDFGScheduleTest, JsonRoundTrip) {
    auto schedule = two_levels();
    auto parsed = SDFGSchedule::from_json(schedule.to_json());
    EXPECT_EQ(parsed.to_json(), schedule.to_json());
    EXPECT_EQ(parsed.subgraphs.at(0).contractions, schedule.subgraphs.at(0).contractions);
    ASSERT_EQ(parsed.subgraphs.size(), 1u);
    EXPECT_EQ(parsed.subgraphs[0].nodes, (std::vector<size_t>{3, 7}));
    EXPECT_EQ(parsed.subgraphs[0].levels[0].properties["variables"]["i"], 4);
}

TEST(SDFGScheduleTest, DistributesOverTheOutermostOwnedLevel) {
    auto schedule = two_levels();
    EXPECT_EQ(schedule.distributed(), 1u);
    schedule.levels[1].owner.clear();
    EXPECT_EQ(schedule.distributed(), 0u);
    schedule.levels.clear();
    EXPECT_EQ(schedule.distributed(), std::nullopt);
}

TEST(SDFGScheduleTest, AliasesShareTheirOriginalsSplit) {
    auto schedule = two_levels();
    EXPECT_EQ(schedule.split("c", 1), (std::vector<int64_t>{4, 1}));
    EXPECT_EQ(schedule.split("c_split", 1), (std::vector<int64_t>{4, 1}));
    EXPECT_EQ(schedule.split("c", 0), std::nullopt);
    EXPECT_EQ(schedule.split("t", 1), std::nullopt);
}

TEST(SDFGScheduleTest, TilesFollowWritersThenAccessesThenAliases) {
    auto schedule = two_levels();
    // A later subgraph that writes a reads it in other tiles.
    SubgraphLevel writer;
    writer.level = 1;
    writer.splits = {{"a", {4, 1}}};
    writer.tiles = {{"a", {32, 256}}, {"c", {16, 128}}};
    schedule.subgraphs.push_back(Subgraph{{9}, {"a"}, {writer}});
    EXPECT_EQ(schedule.tile("a", 1), (std::vector<int64_t>{32, 256}));
    EXPECT_EQ(schedule.tile("c", 1), (std::vector<int64_t>{64, 128}));
    EXPECT_EQ(schedule.tile("c_split", 1), (std::vector<int64_t>{64, 128}));
    EXPECT_EQ(schedule.tile("c", 0), std::nullopt);
}

TEST(SDFGScheduleTest, RecordedInTheMetadata) {
    builder::StructuredSDFGBuilder builder("scheduled", FunctionType_CPU);
    auto& sdfg = builder.subject();
    EXPECT_EQ(scheduling::recorded_schedule(sdfg), nullptr);
    scheduling::record_schedule(sdfg, two_levels());
    auto* recorded = scheduling::recorded_schedule(sdfg);
    ASSERT_NE(recorded, nullptr);
    EXPECT_EQ(recorded->to_json(), two_levels().to_json());
}

TEST(SDFGScheduleTest, RejectsPlansOfANewerFormat) {
    auto json = nlohmann::json::parse(two_levels().to_json());
    EXPECT_EQ(json.at("version").get<int>(), SDFGSchedule::VERSION);
    // Plans that predate versioning read as version 1.
    json.erase("version");
    EXPECT_EQ(SDFGSchedule::from_json(json.dump()).subgraphs.size(), 1u);
    json["version"] = SDFGSchedule::VERSION + 1;
    EXPECT_THROW(SDFGSchedule::from_json(json.dump()), std::invalid_argument);
}
