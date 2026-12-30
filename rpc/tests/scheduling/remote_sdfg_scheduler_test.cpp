#include "sdfg/scheduling/sdfg/remote_sdfg_scheduler.h"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/tiles/library_nodes/tile_copy_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/visitor/for_each.h"

using namespace sdfg;

namespace {

/// The plan SOAP made for matmul_add(1024) on 128 cores that own their L2, L1 and registers.
const char* PLAN_MATMUL_ADD_ON_128_CORES =
    R"({"aliases":{},"bounds":[16777216,16777216,47499473],"bytes":109051904,"levels":[{"bytes":1048576,"owner":"device","processors":128,"tier":"l2"},{"bytes":32768,"owner":"device","processors":128,"tier":"l1"},{"bytes":2048,"owner":"device","processors":128,"tier":"register"}],"placement":{},"processor":"amd_epyc_9554","scheduler":"soap","subgraphs":[{"contractions":[],"levels":[{"bytes":109051904,"level":0,"properties":{"blocks":{"1":64,"17":64,"19":128,"3":128,"5":1024},"loop_variables":{"1":"i","17":"i","19":"j","3":"j","5":"k"},"loops":{"1":64,"17":64,"19":128,"3":128,"5":1024},"reuse":{"i":524288,"j":262144,"k":65536},"variables":{"i":16,"j":8}},"resident":["T"],"splits":{"C":[16,8],"T":[16,8]},"tiles":{"A":[64,1024],"B":[1024,128],"C":[64,128],"D":[64,128],"T":[64,128]}},{"bytes":0,"level":1,"properties":{"loops":{"1":32,"17":32,"19":32,"3":32,"5":64},"reuse":{"i":8192,"j":8192,"k":8192}},"resident":[],"splits":{},"tiles":{"A":[32,64],"B":[64,32],"C":[32,32],"D":[32,32],"T":[32,32]}},{"bytes":0,"level":2,"properties":{"loops":{"1":4,"17":4,"19":16,"3":16,"5":16},"reuse":{"i":1024,"j":256,"k":512}},"resident":[],"splits":{},"tiles":{"A":[4,16],"B":[16,16],"C":[4,16],"D":[4,16],"T":[4,16]}}],"nodes":[1,17],"outputs":["C"]}],"version":1})";

/// The plan SOAP made for matmul_add(256) on one core.
const char* PLAN_MATMUL_ADD_ON_ONE_CORE =
    R"({"aliases":{},"bounds":[1048576,2042483,8421376],"bytes":1048576,"levels":[{"bytes":1048576,"owner":"device","processors":1,"tier":"l2"},{"bytes":32768,"owner":"device","processors":1,"tier":"l1"},{"bytes":2048,"owner":"device","processors":1,"tier":"register"}],"placement":{},"processor":"amd_epyc_9554","scheduler":"soap","subgraphs":[{"contractions":[],"levels":[{"bytes":1048576,"level":0,"properties":{"blocks":{"1":256,"17":256,"19":256,"3":256,"5":256},"loop_variables":{"1":"i","17":"i","19":"j","3":"j","5":"k"},"loops":{"1":128,"17":128,"19":256,"3":256,"5":256},"reuse":{"i":262144,"j":131072,"k":262144},"variables":{}},"resident":["T"],"splits":{"C":[1,1],"T":[1,1]},"tiles":{"A":[128,256],"B":[256,256],"C":[128,256],"D":[128,256],"T":[128,256]}},{"bytes":0,"level":1,"properties":{"loops":{"1":32,"17":32,"19":32,"3":32,"5":64},"reuse":{"i":8192,"j":8192,"k":8192}},"resident":[],"splits":{},"tiles":{"A":[32,64],"B":[64,32],"C":[32,32],"D":[32,32],"T":[32,32]}},{"bytes":0,"level":2,"properties":{"loops":{"1":4,"17":4,"19":16,"3":16,"5":16},"reuse":{"i":1024,"j":256,"k":512}},"resident":[],"splits":{},"tiles":{"A":[4,16],"B":[16,16],"C":[4,16],"D":[4,16],"T":[4,16]}}],"nodes":[1,17],"outputs":["C"]}],"version":1})";

/// The plan SOAP made for time_loop(1 << 16, 0) on 128 cores.
const char* PLAN_TIME_LOOP_ON_128_CORES =
    R"({"aliases":{},"bounds":[786432,786432,786432],"bytes":524288,"levels":[{"bytes":1048576,"owner":"device","processors":128,"tier":"l2"},{"bytes":32768,"owner":"device","processors":128,"tier":"l1"},{"bytes":2048,"owner":"device","processors":128,"tier":"register"}],"placement":{},"processor":"amd_epyc_9554","scheduler":"soap","subgraphs":[{"contractions":[],"levels":[{"bytes":524288,"level":0,"properties":{"blocks":{"1":16,"12":512,"3":512},"loop_variables":{"1":"t","12":"i","3":"i"},"loops":{"1":16,"12":512,"3":512},"reuse":{"i":0,"t":4096},"variables":{"i":128}},"resident":[],"splits":{"A":[128],"B":[128]},"tiles":{"A":[512],"B":[512]}},{"bytes":0,"level":1,"properties":{"loops":{"1":16,"12":512,"3":512},"reuse":{"i":0,"t":4096}},"resident":[],"splits":{},"tiles":{"A":[512],"B":[512]}},{"bytes":0,"level":2,"properties":{"loops":{"1":16,"12":256,"3":256},"reuse":{"i":0,"t":2048}},"resident":[],"splits":{},"tiles":{"A":[256],"B":[256]}}],"nodes":[1],"outputs":["A","B"]}],"version":1})";

/// A plan of time_loop(1024, 1) on one processor that keeps the time loop: its blocks are the whole loops.
const char* PLAN_NEIGHBOR_TIME_LOOP_ON_ONE_CORE =
    R"({"aliases":{},"bounds":[8192],"bytes":8192,"levels":[{"bytes":32768,"owner":"device","processors":1,"tier":"l1"}],"placement":{},"processor":"cores","scheduler":"soap","subgraphs":[{"contractions":[],"levels":[{"bytes":8192,"level":0,"properties":{"blocks":{"1":16,"12":1024,"3":1024},"loop_variables":{"1":"t","12":"x","3":"i"},"loops":{"1":16,"12":1024,"3":1024},"reuse":{},"variables":{}},"resident":[],"splits":{"A":[1],"B":[1]},"tiles":{"A":[1024],"B":[1025]}}],"nodes":[1],"outputs":["A","B"]}],"version":1})";

/// The plan SOAP made for chained_matmuls(256) on two cores.
const char* PLAN_CHAINED_MATMULS_ON_TWO_CORES =
    R"({"aliases":{},"bounds":[1310720,1310720,1310720],"bytes":1572864,"levels":[{"bytes":1048576,"owner":"device","processors":2,"tier":"l2"},{"bytes":32768,"owner":"device","processors":2,"tier":"l1"},{"bytes":2048,"owner":"device","processors":2,"tier":"register"}],"placement":{},"processor":"amd_epyc_9554","scheduler":"soap","subgraphs":[{"contractions":[],"levels":[{"bytes":1572864,"level":0,"properties":{"blocks":{"1":128,"17":128,"19":256,"21":256,"3":256,"5":256},"loop_variables":{"1":"i","17":"i","19":"y","21":"j","3":"j","5":"k"},"loops":{"1":128,"17":128,"19":256,"21":256,"3":256,"5":256},"reuse":{"i":524288,"j":262144,"k":393216,"y":393216},"variables":{"i":2}},"resident":["T"],"splits":{"C":[2,1],"T":[2,1]},"tiles":{"A":[128,256],"B":[256,256],"C":[128,256],"D":[256,256],"T":[128,256]}},{"bytes":0,"level":1,"properties":{"loops":{"1":8,"17":8,"19":128,"21":16,"3":16,"5":128},"reuse":{"i":16384,"j":8192,"k":12288,"y":12288}},"resident":[],"splits":{},"tiles":{"A":[8,128],"B":[128,16],"C":[8,128],"D":[16,128],"T":[8,16]}}],"nodes":[1,17],"outputs":["C"]}],"version":1})";

/// The plan SOAP made for merged_heads(64) on two cores, keeping T whole in their L2s.
const char* PLAN_MERGED_HEADS_ON_TWO_CORES =
    R"({"aliases":{},"bounds":[131072,131072,131072],"bytes":196608,"levels":[{"bytes":1048576,"owner":"device","processors":2,"tier":"l2"},{"bytes":32768,"owner":"device","processors":2,"tier":"l1"},{"bytes":2048,"owner":"device","processors":2,"tier":"register"}],"placement":{},"processor":"amd_epyc_9554","scheduler":"soap","subgraphs":[{"contractions":[],"levels":[{"bytes":196608,"level":0,"properties":{"blocks":{"1":2,"13":64,"15":256,"3":64,"5":64},"loop_variables":{"1":"h","13":"x","15":"e","3":"s","5":"d"},"loops":{"1":2,"13":64,"15":256,"3":64,"5":64},"reuse":{"d":65536,"e":32768,"h":65536,"s":65536,"x":32768},"variables":{"h":2}},"resident":["T"],"splits":{"C":[1,1]},"tiles":{"A":[2,64,64],"C":[64,256]}},{"bytes":0,"level":1,"properties":{"loops":{"1":1,"13":16,"15":256,"3":64,"5":64},"reuse":{"d":16384,"e":16384,"h":16384,"s":16384,"x":16384}},"resident":[],"splits":{},"tiles":{"A":[1,64,64],"C":[16,256]}},{"bytes":0,"level":2,"properties":{"loops":{"1":1,"13":1,"15":256,"3":4,"5":64},"reuse":{"d":1024,"e":1024,"h":1024,"s":1024,"x":1024}},"resident":[],"splits":{},"tiles":{"A":[1,4,64],"C":[1,256]}}],"nodes":[1,13],"outputs":["C"]}],"version":1})";

/// Plans nothing itself: the tests realize the plans above.
class FixedScheduler : public scheduling::sdfg::RemoteSDFGScheduler {
public:
    FixedScheduler() : RemoteSDFGScheduler(nullptr) {
    }

protected:
    std::optional<scheduling::machine_model::MachineModel> processor(const analysis::AnalysisManager&) const override {
        scheduling::machine_model::MachineModel model;
        model.name = "cores";
        return model;
    }
};

/// Records the maps it is asked to parallelize.
class ParallelScheduler : public FixedScheduler {
public:
    using FixedScheduler::FixedScheduler;
    mutable std::vector<std::pair<size_t, std::int64_t>> parallelized;

protected:
    void parallelize(
        builder::StructuredSDFGBuilder&, structured_control_flow::Map& blocks, const scheduling::ScheduleLevel& level
    ) const override {
        parallelized.emplace_back(blocks.element_id(), level.processors);
    }
};

/// Stages the tiles of each scratchpad level in a storage of its own, named after the tier.
class StagingScheduler : public ParallelScheduler {
public:
    using ParallelScheduler::ParallelScheduler;

protected:
    std::optional<types::StorageType> staging_storage(const scheduling::ScheduleLevel& level) const override {
        return types::StorageType("STAGED_" + level.tier);
    }
};

structured_control_flow::StructuredLoop& loop(
    builder::StructuredSDFGBuilder& builder,
    structured_control_flow::Sequence& parent,
    const std::string& variable,
    int64_t extent
) {
    auto v = symbolic::symbol(variable);
    return builder.add_map(
        parent,
        v,
        symbolic::Lt(v, symbolic::integer(extent)),
        symbolic::zero(),
        symbolic::add(v, symbolic::one()),
        structured_control_flow::ScheduleType_Sequential::create()
    );
}

/// S[o] = sum over e of A[e][o] for o < 256, e < 1024: `map o { acc = 0; reduce e: acc += A[256 e + o]; S[o] = acc }`,
/// a reduction between its initialization and its store, the sum a scalar.
std::unique_ptr<StructuredSDFG> column_sums() {
    builder::StructuredSDFGBuilder builder("column_sums", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Scalar f32(types::PrimitiveType::Float);
    types::Pointer desc{f32};
    builder.add_container("A", desc, true);
    builder.add_container("S", desc, true);
    builder.add_container("acc", f32);
    builder.add_container("o", types::Scalar(types::PrimitiveType::Int64));
    builder.add_container("e", types::Scalar(types::PrimitiveType::Int64));
    auto o = symbolic::symbol("o");
    auto e = symbolic::symbol("e");
    auto& columns = loop(builder, root, "o", 256);
    auto& init = builder.add_block(columns.root());
    auto& zero = builder.add_tasklet(init, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(init, builder.add_constant(init, "0.0", f32), zero, "_in", {}, f32);
    builder.add_computational_memlet(init, zero, "_out", builder.add_access(init, "acc"), {}, f32);
    auto& rows = builder.add_reduce(
        columns.root(),
        e,
        symbolic::Lt(e, symbolic::integer(1024)),
        symbolic::zero(),
        symbolic::add(e, symbolic::one()),
        {{.operation = ReductionOperation::Add, .container = "acc"}},
        structured_control_flow::ScheduleType_Sequential::create()
    );
    auto& sum = builder.add_block(rows.root());
    auto& add = builder.add_tasklet(sum, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
    builder.add_computational_memlet(sum, builder.add_access(sum, "acc"), add, "_in1", {}, f32);
    builder.add_computational_memlet(
        sum, builder.add_access(sum, "A"), add, "_in2", {symbolic::add(symbolic::mul(symbolic::integer(256), e), o)}, desc
    );
    builder.add_computational_memlet(sum, add, "_out", builder.add_access(sum, "acc"), {}, f32);
    auto& store = builder.add_block(columns.root());
    auto& copy = builder.add_tasklet(store, data_flow::TaskletCode::assign, "_out", {"_in"});
    builder.add_computational_memlet(store, builder.add_access(store, "acc"), copy, "_in", {}, f32);
    builder.add_computational_memlet(store, copy, "_out", builder.add_access(store, "S"), {o}, desc);
    return builder.move();
}

/// T = A @ B; C = T + D over N x N, T transient.
std::unique_ptr<StructuredSDFG> matmul_add(int64_t n) {
    builder::StructuredSDFGBuilder builder("matmul_add", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Pointer desc{types::Scalar(types::PrimitiveType::Float)};
    types::Scalar index(types::PrimitiveType::Int64);
    for (auto name : {"A", "B", "C", "D"}) {
        builder.add_container(name, desc, true);
    }
    builder.add_container("T", desc);
    for (auto name : {"i", "j", "k", "x", "y"}) {
        builder.add_container(name, index);
    }
    auto i = symbolic::symbol("i");
    auto j = symbolic::symbol("j");
    auto k = symbolic::symbol("k");
    auto N = symbolic::integer(n);
    {
        auto& map_i = loop(builder, root, "i", n);
        auto& map_j = loop(builder, map_i.root(), "j", n);
        auto& reduce_k = builder.add_reduce(
            map_j.root(),
            k,
            symbolic::Lt(k, N),
            symbolic::zero(),
            symbolic::add(k, symbolic::one()),
            {{.operation = ReductionOperation::Add, .container = "T"}},
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(reduce_k.root());
        auto& a = builder.add_access(block, "A");
        auto& b = builder.add_access(block, "B");
        auto& t_in = builder.add_access(block, "T");
        auto& t_out = builder.add_access(block, "T");
        auto& fma = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
        builder.add_computational_memlet(block, a, fma, "_in1", {symbolic::add(symbolic::mul(N, i), k)});
        builder.add_computational_memlet(block, b, fma, "_in2", {symbolic::add(symbolic::mul(N, k), j)});
        builder.add_computational_memlet(block, t_in, fma, "_in3", {symbolic::add(symbolic::mul(N, i), j)});
        builder.add_computational_memlet(block, fma, "_out", t_out, {symbolic::add(symbolic::mul(N, i), j)});
    }
    {
        auto x = symbolic::symbol("x");
        auto y = symbolic::symbol("y");
        auto& map_x = loop(builder, root, "x", n);
        auto& map_y = loop(builder, map_x.root(), "y", n);
        auto& block = builder.add_block(map_y.root());
        auto& t = builder.add_access(block, "T");
        auto& d = builder.add_access(block, "D");
        auto& c = builder.add_access(block, "C");
        auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        auto at = symbolic::add(symbolic::mul(N, x), y);
        builder.add_computational_memlet(block, t, add, "_in1", {at});
        builder.add_computational_memlet(block, d, add, "_in2", {at});
        builder.add_computational_memlet(block, add, "_out", c, {at});
    }
    return builder.move();
}

/// for t < 16: B = A + A; A = B + B over N elements, the second step reading B at @p offset.
std::unique_ptr<StructuredSDFG> time_loop(int64_t n, int64_t offset) {
    builder::StructuredSDFGBuilder builder("time_loop", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Pointer desc{types::Scalar(types::PrimitiveType::Float)};
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("A", desc, true);
    builder.add_container("B", desc, true);
    for (auto name : {"t", "i", "x"}) {
        builder.add_container(name, index);
    }
    auto t = symbolic::symbol("t");
    auto& time =
        builder
            .add_for(root, t, symbolic::Lt(t, symbolic::integer(16)), symbolic::zero(), symbolic::add(t, symbolic::one()));
    auto step = [&](const std::string& variable, const std::string& in, const std::string& out, int64_t shift) {
        auto v = symbolic::symbol(variable);
        auto& map = loop(builder, time.root(), variable, n);
        auto& block = builder.add_block(map.root());
        auto& read = builder.add_access(block, in);
        auto& write = builder.add_access(block, out);
        auto& add = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, read, add, "_in1", {symbolic::add(v, symbolic::integer(shift))});
        builder.add_computational_memlet(block, read, add, "_in2", {symbolic::add(v, symbolic::integer(shift))});
        builder.add_computational_memlet(block, add, "_out", write, {v});
    };
    step("i", "A", "B", 0);
    step("x", "B", "A", offset);
    return builder.move();
}

/// T = A @ B; C = T @ D over N x N, T transient: an MLP without its activation.
std::unique_ptr<StructuredSDFG> chained_matmuls(int64_t n) {
    builder::StructuredSDFGBuilder builder("chained_matmuls", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Pointer desc{types::Scalar(types::PrimitiveType::Float)};
    types::Scalar index(types::PrimitiveType::Int64);
    for (auto name : {"A", "B", "C", "D"}) {
        builder.add_container(name, desc, true);
    }
    builder.add_container("T", desc);
    for (auto name : {"i", "j", "k", "x", "y", "z"}) {
        builder.add_container(name, index);
    }
    auto N = symbolic::integer(n);
    auto matmul = [&](const std::string& left,
                      const std::string& right,
                      const std::string& out,
                      const std::string& row,
                      const std::string& column,
                      const std::string& inner) {
        auto r = symbolic::symbol(row);
        auto c = symbolic::symbol(column);
        auto k = symbolic::symbol(inner);
        auto& map_r = loop(builder, root, row, n);
        auto& map_c = loop(builder, map_r.root(), column, n);
        auto& reduce = builder.add_reduce(
            map_c.root(),
            k,
            symbolic::Lt(k, N),
            symbolic::zero(),
            symbolic::add(k, symbolic::one()),
            {{.operation = ReductionOperation::Add, .container = out}},
            structured_control_flow::ScheduleType_Sequential::create()
        );
        auto& block = builder.add_block(reduce.root());
        auto& fma = builder.add_tasklet(block, data_flow::TaskletCode::fp_fma, "_out", {"_in1", "_in2", "_in3"});
        builder.add_computational_memlet(
            block, builder.add_access(block, left), fma, "_in1", {symbolic::add(symbolic::mul(N, r), k)}
        );
        builder.add_computational_memlet(
            block, builder.add_access(block, right), fma, "_in2", {symbolic::add(symbolic::mul(N, k), c)}
        );
        builder.add_computational_memlet(
            block, builder.add_access(block, out), fma, "_in3", {symbolic::add(symbolic::mul(N, r), c)}
        );
        builder.add_computational_memlet(
            block, fma, "_out", builder.add_access(block, out), {symbolic::add(symbolic::mul(N, r), c)}
        );
    };
    matmul("A", "B", "T", "i", "j", "k");
    matmul("T", "D", "C", "x", "y", "z");
    return builder.move();
}

/// T[s][h][d] = A[h][s][d] over 4 heads of @p n rows of 64 elements, then C[s][e] = T[s][e], e over h and d at once.
std::unique_ptr<StructuredSDFG> merged_heads(int64_t n) {
    int64_t H = 4, S = n, D = 64;
    builder::StructuredSDFGBuilder builder("merged_heads", FunctionType_CPU);
    auto& root = builder.subject().root();
    types::Pointer desc{types::Scalar(types::PrimitiveType::Float)};
    types::Scalar index(types::PrimitiveType::Int64);
    builder.add_container("A", desc, true);
    builder.add_container("C", desc, true);
    builder.add_container("T", desc);
    for (auto name : {"h", "s", "d", "x", "e"}) {
        builder.add_container(name, index);
    }
    auto sym = [](const char* name) {
        return symbolic::symbol(name);
    };
    auto I = [](int64_t v) {
        return symbolic::integer(v);
    };
    {
        auto& mh = loop(builder, root, "h", H);
        auto& ms = loop(builder, mh.root(), "s", S);
        auto& md = loop(builder, ms.root(), "d", D);
        auto& block = builder.add_block(md.root());
        auto& move = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto a =
            symbolic::add(symbolic::mul(I(S * D), sym("h")), symbolic::add(symbolic::mul(I(D), sym("s")), sym("d")));
        auto t =
            symbolic::add(symbolic::mul(I(H * D), sym("s")), symbolic::add(symbolic::mul(I(D), sym("h")), sym("d")));
        builder.add_computational_memlet(block, builder.add_access(block, "A"), move, "_in", {a});
        builder.add_computational_memlet(block, move, "_out", builder.add_access(block, "T"), {t});
    }
    {
        auto& mx = loop(builder, root, "x", S);
        auto& me = loop(builder, mx.root(), "e", H * D);
        auto& block = builder.add_block(me.root());
        auto& move = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto t = symbolic::add(symbolic::mul(I(H * D), sym("x")), sym("e"));
        builder.add_computational_memlet(block, builder.add_access(block, "T"), move, "_in", {t});
        builder.add_computational_memlet(block, move, "_out", builder.add_access(block, "C"), {t});
    }
    return builder.move();
}

/// The loops of the nest from @p loop inwards, each the only loop in the body of the one before, as their counters and
/// iterations.
std::vector<std::pair<std::string, std::int64_t>> nest_of(const structured_control_flow::StructuredLoop& loop) {
    std::vector<std::pair<std::string, std::int64_t>> nest;
    for (auto* current = &loop; current;) {
        auto count = symbolic::expand(current->num_iterations());
        nest.emplace_back(current->indvar()->get_name(), SymEngine::down_cast<const SymEngine::Integer&>(*count).as_int());
        const structured_control_flow::StructuredLoop* inner = nullptr;
        for (size_t i = 0; i < current->root().size(); ++i) {
            if (auto* loop = dynamic_cast<const structured_control_flow::StructuredLoop*>(&current->root().at(i))) {
                inner = inner ? nullptr : loop;
            }
        }
        current = inner;
    }
    return nest;
}

/// The containers of @p sdfg the target stages, and the tile copies under @p node.
std::pair<std::set<std::string>, size_t> staged(const StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode& node) {
    std::set<std::string> buffers;
    for (auto& container : sdfg.containers()) {
        if (sdfg.type(container).storage_type().value().starts_with("STAGED_")) {
            buffers.insert(container);
        }
    }
    size_t copies = 0;
    visitor::for_each_block(node, [&](structured_control_flow::Block& block) {
        for (auto* library : block.dataflow().library_nodes()) {
            copies += dynamic_cast<tiles::TileCopyNode*>(library) != nullptr;
        }
    });
    return {buffers, copies};
}

} // namespace

TEST(RemoteSDFGSchedulerTest, RealizesTheSplitsAndTilesWithLoopTransformations) {
    auto sdfg = matmul_add(1024);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    ParallelScheduler scheduler;
    EXPECT_TRUE(
        scheduler.realize(builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_MATMUL_ADD_ON_128_CORES))
    );
    EXPECT_NO_THROW(builder.subject().validate());

    // T = A @ B on 16 x 8 of the 128 cores, as one parallel map of their blocks, then 2 x 4 x 16 tiles of 32 x 32 x 64
    // in each core's L1 and 8 x 2 x 4 of 4 x 16 x 16 in its registers. C = T + D runs on the same cores in the same
    // map: their blocks fuse before they collapse into one, and each 32 x 32 tile of T is added to D as it is complete.
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1u);
    auto* blocks = dynamic_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_NE(blocks, nullptr);
    EXPECT_EQ(nest_of(*blocks).front().second, 128);
    auto& rows = dynamic_cast<structured_control_flow::StructuredLoop&>(blocks->root().at(blocks->root().size() - 1));
    EXPECT_EQ(nest_of(rows), (std::vector<std::pair<std::string, std::int64_t>>{{"i_tile1", 2}, {"j_tile1", 4}}));
    auto& columns = dynamic_cast<structured_control_flow::StructuredLoop&>(rows.root().at(0));
    ASSERT_EQ(columns.root().size(), 2u);
    auto matmul = nest_of(dynamic_cast<structured_control_flow::StructuredLoop&>(columns.root().at(0)));
    std::vector<std::int64_t> counts;
    for (auto& [counter, count] : matmul) {
        counts.push_back(count);
    }
    EXPECT_EQ(counts, (std::vector<std::int64_t>{16, 8, 2, 4, 4, 16, 16}));
    ASSERT_EQ(scheduler.parallelized.size(), 1u);
    EXPECT_EQ(scheduler.parallelized[0], (std::pair<size_t, std::int64_t>{blocks->element_id(), 128}));
}

TEST(RemoteSDFGSchedulerTest, RunsTheStepsOnOneProcessorAsOneBlock) {
    // On one core, the processors' block of each step is the whole nest: it still runs over a block loop, of one
    // iteration, so that the steps fuse into one program as on several cores.
    auto sdfg = matmul_add(256);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    ParallelScheduler scheduler;
    EXPECT_TRUE(scheduler
                    .realize(builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_MATMUL_ADD_ON_ONE_CORE)));
    EXPECT_NO_THROW(builder.subject().validate());

    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1u);
    auto* blocks = dynamic_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_NE(blocks, nullptr);
    EXPECT_EQ(nest_of(*blocks).front().second, 1);
    ASSERT_EQ(scheduler.parallelized.size(), 1u);
    EXPECT_EQ(scheduler.parallelized[0], (std::pair<size_t, std::int64_t>{blocks->element_id(), 1}));
}

TEST(RemoteSDFGSchedulerTest, RunsTheProcessorsBlocksAroundATimeLoop) {
    // Realized, the cores' blocks run around the time loop, the steps' loops in its body apart.
    constexpr int64_t n = 1 << 16;
    auto sdfg = time_loop(n, 0);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    ParallelScheduler scheduler;
    EXPECT_TRUE(scheduler
                    .realize(builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_TIME_LOOP_ON_128_CORES)));
    EXPECT_NO_THROW(builder.subject().validate());
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1u);
    auto* blocks = dynamic_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_NE(blocks, nullptr);
    structured_control_flow::For* inner_time = nullptr;
    std::function<void(structured_control_flow::Sequence&)> find = [&](auto& sequence) {
        for (size_t k = 0; k < sequence.size(); ++k) {
            if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(k))) {
                if (loop->indvar()->get_name() == "t") {
                    inner_time = dynamic_cast<structured_control_flow::For*>(loop);
                }
                find(loop->root());
            }
        }
    };
    find(blocks->root());
    ASSERT_NE(inner_time, nullptr);
    EXPECT_EQ(inner_time->root().size(), 2u);
}

TEST(RemoteSDFGSchedulerTest, RunsATimeLoopWhoseStepsDoNotFuseAsOneBlock) {
    // The second step reads B at an offset, so the steps do not fuse; on one processor, the plan cuts no loop: the
    // block, a map of one iteration, runs the whole time loop and stages A and B around it.
    auto sdfg = time_loop(1024, 1);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    StagingScheduler scheduler;
    EXPECT_TRUE(scheduler.realize(
        builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_NEIGHBOR_TIME_LOOP_ON_ONE_CORE)
    ));
    EXPECT_NO_THROW(builder.subject().validate());
    auto& sdfg_ = builder.subject();
    auto& root = sdfg_.root();
    ASSERT_EQ(root.size(), 1u);
    auto* blocks = dynamic_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_NE(blocks, nullptr);
    EXPECT_TRUE(symbolic::eq(blocks->num_iterations(), symbolic::one()));
    ASSERT_EQ(scheduler.parallelized.size(), 1u);
    EXPECT_EQ(scheduler.parallelized[0], (std::pair<size_t, std::int64_t>{blocks->element_id(), 1}));
    // Copies of A and B into the staged tier, the time loop, and the copies back.
    structured_control_flow::For* time = nullptr;
    size_t copies = 0;
    for (size_t k = 0; k < blocks->root().size(); ++k) {
        if (auto* loop = dynamic_cast<structured_control_flow::For*>(&blocks->root().at(k))) {
            time = loop;
        } else if (auto* block = dynamic_cast<structured_control_flow::Block*>(&blocks->root().at(k))) {
            for (auto* node : block->dataflow().library_nodes()) {
                copies += dynamic_cast<tiles::TileCopyNode*>(node) != nullptr;
            }
        }
    }
    ASSERT_NE(time, nullptr);
    EXPECT_EQ(time->indvar()->get_name(), "t");
    EXPECT_EQ(copies, 4u);
    visitor::for_each_block(*time, [&](structured_control_flow::Block& block) {
        for (auto* access : block.dataflow().data_nodes()) {
            if (sdfg_.exists(access->data()) && sdfg_.kind(access->data()) != types::TypeID::Scalar) {
                EXPECT_EQ(sdfg_.type(access->data()).storage_type().value(), "STAGED_l1") << access->data();
            }
        }
    });
}

TEST(RemoteSDFGSchedulerTest, FusesTheTilesOfASubgraphsSteps) {
    // On two cores, T = A @ B and C = T @ D split their rows alike and hand T on in each core's L1.
    auto sdfg = chained_matmuls(256);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    ParallelScheduler scheduler;
    EXPECT_TRUE(scheduler.realize(
        builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_CHAINED_MATMULS_ON_TWO_CORES)
    ));
    EXPECT_NO_THROW(builder.subject().validate());

    // One map over the cores' blocks of rows, one over their tiles of rows, then a sequential loop over T's tiles of
    // columns: each produces its tile of T, which the second matmul consumes right away.
    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1u);
    auto* blocks = dynamic_cast<structured_control_flow::Map*>(&root.at(0));
    ASSERT_NE(blocks, nullptr);
    ASSERT_EQ(blocks->root().size(), 1u);
    auto* rows = dynamic_cast<structured_control_flow::Map*>(&blocks->root().at(0));
    ASSERT_NE(rows, nullptr);
    ASSERT_EQ(rows->root().size(), 1u);
    auto* columns = dynamic_cast<structured_control_flow::For*>(&rows->root().at(0));
    ASSERT_NE(columns, nullptr);
    EXPECT_TRUE(symbolic::eq(symbolic::expand(columns->num_iterations()), symbolic::integer(16)));
    EXPECT_EQ(columns->root().size(), 2u);
}

TEST(RemoteSDFGSchedulerTest, StagesTheTilesOfTheLevelsTheTargetStages) {
    // As FusesTheTilesOfASubgraphsSteps, with each core's L1 a scratchpad: the loops of each tile copy A's, B's and
    // D's tiles in and C's out, and T's tile stays in L1 between the two steps.
    auto sdfg = chained_matmuls(256);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    StagingScheduler scheduler;
    EXPECT_TRUE(scheduler.realize(
        builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_CHAINED_MATMULS_ON_TWO_CORES)
    ));
    EXPECT_NO_THROW(builder.subject().validate());

    auto& root = builder.subject().root();
    ASSERT_EQ(root.size(), 1u);
    auto [buffers, copies] = staged(builder.subject(), root.at(0));
    EXPECT_FALSE(buffers.empty());
    EXPECT_GT(copies, 0u);
    // Every access to the arguments and to T in the steps' loops goes through a staged buffer.
    visitor::for_each_block(root.at(0), [&](structured_control_flow::Block& block) {
        bool copy = false;
        for (auto* library : block.dataflow().library_nodes()) {
            copy |= dynamic_cast<tiles::TileCopyNode*>(library) != nullptr;
        }
        if (copy) {
            return;
        }
        for (auto* node : block.dataflow().data_nodes()) {
            for (auto name : {"A", "B", "C", "D", "T"}) {
                EXPECT_NE(node->data(), name) << "an access to " << name << " is not staged";
            }
        }
    });
}

TEST(RemoteSDFGSchedulerTest, KeepsTheSumsOfATiledReductionStagedAcrossItsTiles) {
    // T = A @ B sums over tiles of K: each tile of T is the same in all of them, so it is staged once around their loop
    // rather than copied in and out in each.
    auto sdfg = matmul_add(1024);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    StagingScheduler scheduler;
    EXPECT_TRUE(
        scheduler.realize(builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_MATMUL_ADD_ON_128_CORES))
    );
    EXPECT_NO_THROW(builder.subject().validate());

    size_t copies = 0;
    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& block) {
        for (auto* library : block.dataflow().library_nodes()) {
            if (!dynamic_cast<tiles::TileCopyNode*>(library)) {
                continue;
            }
            bool sums = std::ranges::any_of(block.dataflow().data_nodes(), [](auto* node) {
                return node->data() == "T";
            });
            if (!sums) {
                continue;
            }
            ++copies;
            for (auto* node : structured_control_flow::ControlFlowNode::parent_chain(block)) {
                if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(node)) {
                    EXPECT_FALSE(loop->indvar()->get_name().starts_with("k")) << "T is copied in a loop over K";
                }
            }
        }
    });
    EXPECT_GT(copies, 0u);
}

TEST(RemoteSDFGSchedulerTest, StagesWhatALevelKeepsForTheWholeSubgraph) {
    // The second step's columns span T's heads and elements at once, so the steps share no tiles of T and the plan
    // keeps T whole in a level. The steps still reach it only through the staged tier, which takes it on from one
    // step to the next.
    auto sdfg = merged_heads(64);
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    StagingScheduler scheduler;
    EXPECT_TRUE(scheduler.realize(
        builder, analysis_manager, scheduling::SDFGSchedule::from_json(PLAN_MERGED_HEADS_ON_TWO_CORES)
    ));
    EXPECT_NO_THROW(builder.subject().validate());

    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& block) {
        if (std::ranges::any_of(block.dataflow().library_nodes(), [](auto* library) {
                return dynamic_cast<tiles::TileCopyNode*>(library) != nullptr ||
                       dynamic_cast<stdlib::MallocNode*>(library) != nullptr ||
                       dynamic_cast<stdlib::FreeNode*>(library) != nullptr;
            })) {
            return;
        }
        for (auto* node : block.dataflow().data_nodes()) {
            EXPECT_NE(node->data(), "T") << "an access to T is not staged";
        }
    });
}

TEST(RemoteSDFGSchedulerTest, SendsTheRequestAsJson) {
    auto sdfg = matmul_add(64);
    scheduling::machine_model::MachineModel model;
    model.name = "cores";
    model.concurrency = {{"device", 4}};
    model.memories = {{.name = "l1", .size_bytes = 4096, .owner = "device", .scratchpad = true}};
    auto request = FixedScheduler().request(*sdfg, model);
    request.element_bytes = {{"T", 16}};

    auto sent = scheduling::PlanningRequest::from_json(request.to_json());
    auto fields = [](const scheduling::PlanningRequest& request) {
        auto j = request.to_json();
        j.erase("sdfg");
        return j;
    };
    EXPECT_EQ(fields(sent), fields(request));
    EXPECT_EQ(sent.sdfg->root().at(0).element_id(), sdfg->root().at(0).element_id());
    EXPECT_EQ(sent.origins.at(sdfg->root().at(1).element_id()), sdfg->root().at(1).element_id());
    ASSERT_EQ(sent.levels.size(), 1u);
    EXPECT_EQ(sent.levels[0].processors, 4);
    EXPECT_EQ(sent.tile_bytes, std::vector<std::int64_t>{4096});

    auto newer = request.to_json();
    newer["version"] = scheduling::PlanningRequest::VERSION + 1;
    EXPECT_THROW(scheduling::PlanningRequest::from_json(newer), std::invalid_argument);
}

TEST(RemoteSDFGSchedulerTest, CutsAReductionBetweenItsInitializationAndStoreAsAPerfectNest) {
    // The plan tiles the rows of the column sums, a loop in the middle of three children: realize gives the
    // initialization and the store loops of their own, the sum an element per column, and cuts the rows.
    auto sdfg = column_sums();
    auto& columns = static_cast<structured_control_flow::Map&>(sdfg->root().at(0));
    auto& rows = static_cast<structured_control_flow::Reduce&>(columns.root().at(1));
    auto map_id = std::to_string(columns.element_id());
    auto rows_id = std::to_string(rows.element_id());
    auto plan = std::string(R"({"aliases":{},"bounds":[1049600],"bytes":1049600,"levels":[{"bytes":32768,"owner":"device",)") +
                R"("processors":1,"tier":"l1"}],"placement":{},"processor":"cores","scheduler":"soap","subgraphs":[)" +
                R"({"contractions":[],"levels":[{"bytes":1049600,"level":0,"properties":{"blocks":{")" + map_id +
                R"(":256,")" + rows_id + R"(":1024},"loop_variables":{")" + map_id + R"(":"o",")" + rows_id +
                R"(":"e"},"loops":{")" + map_id + R"(":256,")" + rows_id + R"(":128},"reuse":{},"variables":{}},)" +
                R"("resident":["acc"],"splits":{"S":[1]},"tiles":{"A":[128,256],"S":[256]}}],"nodes":[)" + map_id +
                R"(],"outputs":["S"]}],"version":1})";
    builder::StructuredSDFGBuilder builder(sdfg);
    analysis::AnalysisManager analysis_manager(builder.subject());
    StagingScheduler scheduler;
    EXPECT_TRUE(scheduler.realize(builder, analysis_manager, scheduling::SDFGSchedule::from_json(plan)));
    EXPECT_NO_THROW(builder.subject().validate());

    auto& sdfg_ = builder.subject();
    // The sums, an element per column, staged in the tier: their copy is all that remains.
    std::string expanded;
    for (auto& container : sdfg_.containers()) {
        if (container.find("acc_expanded") != std::string::npos) {
            expanded = container;
        }
    }
    ASSERT_FALSE(expanded.empty());
    EXPECT_EQ(sdfg_.type(expanded).storage_type().value(), "STAGED_l1");
    // The rows run in tiles of 128, a tile loop around the reduction, which sums into the element.
    bool tiled = false;
    std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
        if (auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
            tiled |= symbolic::eq(loop->stride(), symbolic::integer(128));
            if (auto* reduce = dynamic_cast<structured_control_flow::Reduce*>(loop)) {
                EXPECT_EQ(reduce->reductions().front().container, expanded);
            }
            visit(loop->root());
        } else if (auto* sequence = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t k = 0; k < sequence->size(); ++k) {
                visit(sequence->at(k));
            }
        }
    };
    visit(sdfg_.root());
    EXPECT_TRUE(tiled);
}
