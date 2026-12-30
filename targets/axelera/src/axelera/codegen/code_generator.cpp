#include "docc/target/axelera/codegen/code_generator.h"
#include <sdfg/symbolic/polynomials.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include "docc/target/axelera/analysis/container_elements.h"
#include "docc/target/axelera/analysis/declarations.h"
#include "docc/target/axelera/codegen/datapath_dispatcher.h"
#include "docc/target/axelera/legality/datapath.h"
#include "docc/target/axelera/legality/unsupported.h"

#include "docc/target/axelera/analysis/row_program.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <functional>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <unordered_set>

#include <nlohmann/json.hpp>
#include <sdfg/analysis/arguments_analysis.h>
#include <sdfg/analysis/users.h>
#include <sdfg/codegen/dispatchers/node_dispatcher_registry.h>
#include <sdfg/codegen/instrumentation/arg_capture_plan.h>
#include <sdfg/codegen/instrumentation/instrumentation_plan.h>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/math/cmath/cmath_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/copy_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/argmax_node.h>
#include <sdfg/data_flow/library_nodes/math/tensor/reduce_ops/argsort_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/memory/layout.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/structured_control_flow/return.h>
#include <sdfg/types/array.h>
#include <sdfg/types/utils.h>
#include <sdfg/visitor/for_each.h>

#include "docc/target/axelera/analysis/core_plan.h"
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/codegen/datapath.h"
#include "docc/target/axelera/codegen/program_emitter.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/library_nodes/lane_gather_node.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/options.h"
#include "docc/target/axelera/plugin.h"
#include "docc/target/axelera/transformations/array_padding.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

namespace {

std::string join(const std::vector<std::string>& parts) {
    std::string result;
    for (size_t i = 0; i < parts.size(); ++i) {
        result += (i > 0 ? ", " : "") + parts[i];
    }
    return result;
}

/// Marks the C calls of sequential loops among the core's tasks; see emit_loop_marker.
constexpr uint64_t LOOP_MAGIC = 0xD0CC100F;
/// The loops a module may replay: the cores' C functions keep a trip per loop number below it.
constexpr int64_t MAX_LOOPS = 256;

} // namespace

std::string AxScriptCodeGenerator::with_loops(const char* source) const {
    std::string result = source;
    auto count = std::to_string(std::max<int64_t>(loops_, 1));
    for (size_t at; (at = result.find("@LOOPS@")) != std::string::npos;) {
        result.replace(at, 7, count);
    }
    return result;
}

namespace {

/// Stands for the sync on the module's buffers around a loop marker, which are known only at the end.
constexpr const char* LOOP_FENCE = "_DOCC_LOOP_FENCE_";

/// The C function that runs sequential loops on @p core. Each core runs its own kernel, whose task stream it names.
std::string loop_function(int64_t core) {
    return "_docc_loop_c" + std::to_string(core);
}

/**
 * The C function of loop_function, with @CORE@ for the core. A marker is a FUNCTION task with the arguments (magic,
 * loop, kind, trips). The end marker finds the tasks between the begin marker of its loop and itself in the kernel's
 * packed task stream (chunks of tasks, each with its size in bytes) and runs them once less than the loop iterates.
 * The begin marker, outside the body, records the trip count: offset + scale times the integer argument in the first
 * lane of the count buffer, a float32 copy of it in L1 (exact up to 2^24), divided by divisor (rounded down). A body
 * split over chunks runs piece by piece.
 */
constexpr const char* LOOP_SOURCE = R"(
#include <stdint.h>
#include <cache.h>
#include <datapath.h>
#include <task_handler.h>

/* One of the names is the kernel's own stream, defined before; the attribute only makes the others optional. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
extern task_handler_stream_t ai_core_kernel_@CORE@_packed_tasks_stream __attribute__((weak));
extern task_handler_stream_t docc_kernel_ai_core_kernel_@CORE@_packed_tasks_stream __attribute__((weak));
extern task_handler_stream_t docc_kernel_packed_tasks_stream __attribute__((weak));
#pragma clang diagnostic pop

static const uint64_t* _docc_loop_marker_c@CORE@(const uint8_t* task) {
    const task_handler_task_header_t* header = (const task_handler_task_header_t*)task;
    if (header->type != TASK_HANDLER_TASK_TYPE_FUNCTION) return 0;
    const task_handler_function_task_t* call = (const task_handler_function_task_t*)task;
    if (call->payload.packed.count < 5 || call->payload.packed.arguments[0] != @MAGIC@ull) return 0;
    return call->payload.packed.arguments;
}

static int64_t _docc_loop_trips_c@CORE@[@LOOPS@];
/* The trip each loop runs, from 0, which loads and copies at elements its counter selects read. */
int64_t _docc_loop_trip_c@CORE@[@LOOPS@];

static int _docc_loop_c@CORE@(cfunc_ctx_t* ctx) {
    uint64_t loop = ctx->api->get_uint64_arg(ctx, 1);
    uint64_t kind = ctx->api->get_uint64_arg(ctx, 2);
    int64_t offset = ctx->api->get_int64_arg(ctx, 3);
    int64_t scale = ctx->api->get_int64_arg(ctx, 4);
#ifdef DOCC_LOOP_BANDS
    int64_t divisor = ctx->api->get_int64_arg(ctx, 5);
    int64_t cap = ctx->api->get_int64_arg(ctx, 6);
    uint64_t outer = ctx->api->get_uint64_arg(ctx, 7);
#endif
    cfunc_dltensor_t count_buffer;
    ctx->api->get_dltensor_arg(ctx, 8, &count_buffer);
    if (ctx->api->has_error(ctx) || loop >= @LOOPS@) return -1;
    if (kind == 0) {
        int64_t trips = offset;
        if (scale != 0) {
            /* A DMA wrote the count into L1 behind the data cache. */
            _docc_flush(count_buffer.data, sizeof(float));
            trips += scale * (int64_t)((const float*)count_buffer.data)[0];
        }
#ifdef DOCC_LOOP_BANDS
        /* Truncation of a negative count leaves it below 1 as well. */
        if (divisor > 1) trips /= divisor;
        /* A loop in a band of the outer loop's iterations runs the rest of its count from the outer trip on, at most
           cap times. */
        if (cap > 0 && outer < @LOOPS@) {
            int64_t rest = trips - cap * _docc_loop_trip_c@CORE@[outer];
            trips = rest < cap ? rest : cap;
        }
#endif
        if (trips < 1) {
            /* The body runs once anyway; the host reports the count. */
            _docc_report(ctx, 9, 3.0f);
            trips = 1;
        }
        _docc_loop_trips_c@CORE@[loop] = trips;
        _docc_loop_trip_c@CORE@[loop] = 0;
        return 0;
    }
    uint64_t trips = (uint64_t)(_docc_loop_trips_c@CORE@[loop] - 1);
    if (trips == 0) return 0;
    /* The kernel's stream is named after it: alone (alto), prefixed with the graph's name (docc's graph models, see
       docc.axelera.device.GRAPH), or after the graph alone if it is the graph's only kernel. */
    const task_handler_stream_t* volatile streams[3] = {
        &ai_core_kernel_@CORE@_packed_tasks_stream, &docc_kernel_ai_core_kernel_@CORE@_packed_tasks_stream,
        &docc_kernel_packed_tasks_stream
    };
    const task_handler_stream_t* stream = streams[0] ? streams[0] : streams[1] ? streams[1] : streams[2];
    /* A body it cannot replay is reported rather than failing the kernel, which would leave the card unusable. */
    if (!stream) {
        _docc_report(ctx, 9, 4.0f);
        return 0;
    }
    /* The body's runs of consecutive tasks, one per chunk of the stream it spans. */
    const uint8_t* start[32];
    uint32_t count[32];
    size_t bytes[32];
    int pieces = 0, inside = 0, found = 0;
    /* Per unit, the instruction loads before the body that its state still holds, in order, and the units the body
       loads again: alto loads a unit's instructions again where they do not all fit, so a replayed trip first restores
       what the body started with. A load replaces the earlier ones whose instructions it overwrites, so that a body
       after other programs restores its own state, not theirs. */
    const uint8_t* loaded[32][8];
    uint8_t loads[32] = {0};
    uint32_t reloaded = 0;
    const uint8_t* chunk = (const uint8_t*)stream->chunks;
    for (uint32_t c = 0; c < stream->chunk_count && !found; ++c) {
        const task_handler_chunk_t* header = (const task_handler_chunk_t*)chunk;
        const uint8_t* task = (const uint8_t*)header->payload;
        for (uint32_t t = 0; t < header->header.count; ++t) {
            const uint64_t* marker = _docc_loop_marker_c@CORE@(task);
            uint16_t size = ((const task_handler_task_header_t*)task)->size;
            if (((const task_handler_task_header_t*)task)->type == TASK_HANDLER_TASK_TYPE_INSTRUCTION) {
                uint8_t unit = ((const task_handler_instruction_task_t*)task)->payload.packed.target % 32;
                const task_handler_instruction_task_t* load = (const task_handler_instruction_task_t*)task;
                if (inside) {
                    reloaded |= 1u << unit;
                } else if (loads[unit] <= 8) {
                    uint32_t from = load->payload.packed.offset, to = from + load->payload.packed.count;
                    uint8_t kept = 0;
                    for (uint8_t k = 0; k < loads[unit]; ++k) {
                        const task_handler_instruction_task_t* earlier =
                            (const task_handler_instruction_task_t*)loaded[unit][k];
                        uint32_t start = earlier->payload.packed.offset, end = start + earlier->payload.packed.count;
                        if (start < from || end > to) loaded[unit][kept++] = loaded[unit][k];
                    }
                    loads[unit] = kept;
                    if (kept < 8) {
                        loaded[unit][loads[unit]++] = task;
                    } else {
                        /* More loads than it keeps: the unit's state before the body is unknown. */
                        loads[unit] = 9;
                    }
                }
            }
            if (marker && marker[1] == loop && marker[2] == 0) {
                inside = 1;
                pieces = 0;
            } else if (marker && marker[1] == loop && marker[2] == 1) {
                found = 1;
                break;
            } else if (inside) {
                if (pieces == 0 || start[pieces - 1] + bytes[pieces - 1] != task) {
                    if (pieces == 32) {
                        _docc_report(ctx, 9, 4.0f);
                        return 0;
                    }
                    start[pieces] = task;
                    count[pieces] = 0;
                    bytes[pieces] = 0;
                    ++pieces;
                }
                count[pieces - 1] += 1;
                bytes[pieces - 1] += size;
            }
            task += size;
        }
        chunk += stream->chunk_sizes[c];
    }
    if (!found || !inside) {
        _docc_report(ctx, 9, 4.0f);
        return 0;
    }
    /* Each task_handler_run_packed_tasks waits for the datapaths to be idle when it returns, so a call must not end
       between the commands of one datapath, which never completes then. alto issues each datapath's commands as one
       run of consecutive command tasks, so a run that crosses into the next chunk is copied to be replayed whole. */
    static uint64_t joined[512];
    for (uint64_t trip = 0; trip < trips; ++trip) {
        /* A trip may end with datapaths running: each trip starts once all are idle. */
        if (datapath_poll_idle() != DATAPATH_STATUS_OK) {
            _docc_report(ctx, 9, 5.0f);
            datapath_enable_execution();
            return 0;
        }
        _docc_loop_trip_c@CORE@[loop] = (int64_t)trip + 1;
        for (uint32_t unit = 0; unit < 32; ++unit) {
            if (!((reloaded >> unit) & 1)) continue;
            if (loads[unit] > 8) {
                _docc_report(ctx, 9, 4.0f);
                datapath_enable_execution();
                return 0;
            }
            for (uint8_t k = 0; k < loads[unit]; ++k) {
                const task_handler_task_header_t* load = (const task_handler_task_header_t*)loaded[unit][k];
                if (task_handler_run_packed_tasks(load, 1, load->size) != TASK_HANDLER_STATUS_OK) {
                    _docc_report(ctx, 9, 5.0f);
                    datapath_enable_execution();
                    return 0;
                }
            }
        }
        const uint8_t* from = start[0];
        uint32_t tasks = count[0];
        for (int i = 0; i < pieces; ++i) {
            /* The commands this piece ends with, which continue if the next piece starts with a command. */
            const uint8_t* tail = from;
            uint32_t before_tail = 0, in_tail = 0;
            const uint8_t* task = from;
            for (uint32_t t = 0; t < tasks; ++t) {
                const task_handler_task_header_t* header = (const task_handler_task_header_t*)task;
                if (header->type == TASK_HANDLER_TASK_TYPE_COMMAND) {
                    if (in_tail++ == 0) tail = task;
                } else {
                    before_tail += in_tail + 1;
                    in_tail = 0;
                }
                task += header->size;
            }
            const uint8_t* next = i + 1 < pieces ? start[i + 1] : 0;
            int crosses = in_tail > 0 && next && ((const task_handler_task_header_t*)next)->type == TASK_HANDLER_TASK_TYPE_COMMAND;
            uint32_t own = crosses ? before_tail : tasks;
            size_t own_bytes = crosses ? (size_t)(tail - from) : (size_t)(task - from);
            if (own > 0 && task_handler_run_packed_tasks(from, own, own_bytes) != TASK_HANDLER_STATUS_OK) {
                _docc_report(ctx, 9, 5.0f);
                datapath_enable_execution();
                return 0;
            }
            if (i + 1 == pieces) break;
            from = next;
            tasks = count[i + 1];
            if (!crosses) continue;
            /* Join the run: its tasks in this piece, then the next piece's leading commands. */
            size_t length = (size_t)(task - tail), at = length;
            uint32_t joined_tasks = in_tail;
            while (tasks > 0 && ((const task_handler_task_header_t*)from)->type == TASK_HANDLER_TASK_TYPE_COMMAND) {
                uint32_t size = ((const task_handler_task_header_t*)from)->size;
                if (at + size > sizeof(joined)) {
                    _docc_report(ctx, 9, 4.0f);
                    datapath_enable_execution();
                    return 0;
                }
                if (joined_tasks == in_tail) {
                    if (length > sizeof(joined)) {
                        _docc_report(ctx, 9, 4.0f);
                        datapath_enable_execution();
                        return 0;
                    }
                    __builtin_memcpy(joined, tail, length);
                }
                __builtin_memcpy((uint8_t*)joined + at, from, size);
                at += size;
                from += size;
                --tasks;
                ++joined_tasks;
            }
            if (task_handler_run_packed_tasks(joined, joined_tasks, at) != TASK_HANDLER_STATUS_OK) {
                _docc_report(ctx, 9, 5.0f);
                datapath_enable_execution();
                return 0;
            }
        }
    }
    /* The stream this function runs in goes on with the datapaths enabled, as it found them. */
    datapath_enable_execution();
    return 0;
}
)";

/// The array element @p block copies into a scalar, if it consists of only that: (array, element offset, scalar).
struct ScalarLoad {
    std::string source;
    sdfg::symbolic::Expression offset;
    std::string target;
};

/// The loads @p block consists of, if it consists only of independent assignments of array elements to transient
/// scalars; none otherwise.
std::vector<ScalarLoad> scalar_loads(const StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    if (dataflow.nodes().empty() || dataflow.nodes().size() != 3 * dataflow.tasklets().size() ||
        dataflow.edges().size() != 2 * dataflow.tasklets().size() || !dataflow.library_nodes().empty()) {
        return {};
    }
    std::vector<ScalarLoad> loads;
    for (auto* tasklet : dataflow.tasklets()) {
        if (tasklet->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*tasklet) != 1 ||
            dataflow.out_degree(*tasklet) != 1) {
            return {};
        }
        auto& edge = *dataflow.in_edges(*tasklet).begin();
        auto source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
        auto& out = *dataflow.out_edges(*tasklet).begin();
        auto target = dynamic_cast<const data_flow::AccessNode*>(&out.dst());
        if (!source || dynamic_cast<const data_flow::ConstantNode*>(source) || !target) {
            return {};
        }
        auto* scalar = dynamic_cast<const types::Scalar*>(&sdfg.type(target->data()));
        auto strides = codegen::element_strides(sdfg.type(source->data()));
        if (!scalar || !sdfg.is_transient(target->data()) || strides.empty() ||
            strides.size() != edge.subset().size()) {
            return {};
        }
        sdfg::symbolic::Expression offset = sdfg::symbolic::zero();
        for (size_t d = 0; d < strides.size(); ++d) {
            offset = sdfg::symbolic::add(offset, sdfg::symbolic::mul(sdfg::symbolic::integer(strides[d]), edge.subset()[d]));
        }
        loads.push_back(ScalarLoad{source->data(), sdfg::symbolic::expand(offset), target->data()});
    }
    return loads;
}

/// The copy @p block consists of, if its source offset or its target offset depends on @p selectors (loaded scalars
/// and counters of replayed loops): an indexed copy of `elements` contiguous elements from `source` at `offset` to the
/// start of `target`, or, if it is a `store`, from `source` at the fixed `block_offset` to `target` at `offset`.
struct IndexedCopy {
    std::string source;
    std::string target;
    sdfg::symbolic::Expression offset;
    int64_t elements;
    bool store = false;
    int64_t block_offset = 0;
};

std::optional<IndexedCopy> indexed_copy(
    const StructuredSDFG& sdfg, structured_control_flow::Block& block, const std::set<std::string>& selectors
) {
    auto nodes = block.dataflow().library_nodes();
    auto copy = nodes.size() == 1 ? dynamic_cast<const math::tensor::TensorCopyNode*>(*nodes.begin()) : nullptr;
    if (!copy || copy->layout_x().dims() != 1) {
        return std::nullopt;
    }
    auto selected = [&](const sdfg::symbolic::Expression& offset) {
        return std::ranges::any_of(SymEngine::free_symbols(*offset), [&](auto& symbol) {
            return selectors.contains(SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name());
        });
    };
    auto from = sdfg::symbolic::expand(copy->layout_x().offset());
    auto to = sdfg::symbolic::expand(copy->layout_y().offset());
    if (!selected(from) && !selected(to)) {
        return std::nullopt;
    }
    bool store = selected(to);
    auto offset = store ? to : from;
    auto elements = sdfg::symbolic::expand(copy->layout_x().get_dim(0));
    // The other side is a block of its array's own: from its start, or, for a store, from a fixed element.
    if ((store && !SymEngine::is_a<SymEngine::Integer>(*from)) || (!store && !sdfg::symbolic::eq(to, sdfg::symbolic::zero())) ||
        copy->layout_y().dims() != 1 || !sdfg::symbolic::eq(copy->layout_x().get_stride(0), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(copy->layout_y().get_stride(0), sdfg::symbolic::one()) ||
        !SymEngine::is_a<SymEngine::Integer>(*elements)) {
        legality::unsupported(
            "a copy of other than a fixed number of contiguous elements at the offset " + offset->__str__() +
            " from or to the start of another array"
        );
    }
    std::string source, target;
    for (auto& edge : block.dataflow().in_edges(*copy)) {
        auto& name = static_cast<const data_flow::AccessNode&>(edge.src()).data();
        (edge.dst_conn() == "X" ? source : target) = name;
    }
    return IndexedCopy{
        source,
        target,
        offset,
        SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int(),
        store,
        store ? SymEngine::down_cast<const SymEngine::Integer&>(*from).as_int() : 0
    };
}

std::optional<ArgStep> arg_step(structured_control_flow::Block& block) {
    auto nodes = block.dataflow().library_nodes();
    if (nodes.size() != 1) {
        return std::nullopt;
    }
    auto* node = dynamic_cast<const math::tensor::ReduceNode*>(*nodes.begin());
    bool sort = node && dynamic_cast<const math::tensor::ArgSortNode*>(node);
    if (!node || (!sort && !dynamic_cast<const math::tensor::ArgMaxNode*>(node))) {
        return std::nullopt;
    }
    ArgStep step{.sort = sort};
    for (auto& edge : block.dataflow().in_edges(*node)) {
        auto& name = static_cast<const data_flow::AccessNode&>(edge.src()).data();
        (edge.dst_conn() == "X" ? step.input : step.output) = name;
    }
    for (auto& dim : node->shape()) {
        auto size = sdfg::symbolic::expand(dim);
        if (!SymEngine::is_a<SymEngine::Integer>(*size)) {
            legality::unsupported(node->code().value() + " over a shape not fixed when compiling");
        }
        step.shape.push_back(SymEngine::down_cast<const SymEngine::Integer&>(*size).as_int());
    }
    step.axis = node->axes().front() < 0 ? node->axes().front() + static_cast<int64_t>(step.shape.size())
                                         : node->axes().front();
    if (step.shape.empty() || step.shape.size() > 2) {
        legality::unsupported(node->code().value() + " over " + std::to_string(step.shape.size()) + " dimensions");
    }
    return step;
}

/// The element copies @p block consists of, at offsets affine in @p counter (if not null), which takes @p count values
/// from @p first in unit steps.
std::vector<ElementCopy> element_copies(
    const StructuredSDFG& sdfg,
    structured_control_flow::Block& block,
    const std::set<std::string>& uniforms,
    const sdfg::symbolic::Symbol& counter = SymEngine::null,
    int64_t first = 0,
    int64_t count = 1
) {
    auto& graph = block.dataflow();
    std::vector<ElementCopy> copies;
    if (!graph.library_nodes().empty() || graph.tasklets().empty()) {
        return {};
    }
    // (offset at trip 0, step per trip)
    auto affine = [&](const std::string& name,
                      const data_flow::Subset& subset) -> std::optional<std::pair<int64_t, int64_t>> {
        if (subset.empty()) {
            return uniforms.contains(name) ? std::optional(std::pair<int64_t, int64_t>{0, 0}) : std::nullopt;
        }
        auto strides = codegen::element_strides(sdfg.type(name));
        if (strides.size() != subset.size()) {
            return std::nullopt;
        }
        sdfg::symbolic::Expression flat = sdfg::symbolic::zero();
        for (size_t d = 0; d < strides.size(); ++d) {
            flat = sdfg::symbolic::add(flat, sdfg::symbolic::mul(sdfg::symbolic::integer(strides[d]), subset[d]));
        }
        flat = sdfg::symbolic::expand(flat);
        auto at = [&](int64_t t) {
            return counter.is_null() ? flat
                                     : sdfg::symbolic::expand(sdfg::symbolic::subs(flat, counter, sdfg::symbolic::integer(first + t)));
        };
        auto first = at(0), second = at(1);
        if (!SymEngine::is_a<SymEngine::Integer>(*first) || !SymEngine::is_a<SymEngine::Integer>(*second)) {
            return std::nullopt;
        }
        auto base = SymEngine::down_cast<const SymEngine::Integer&>(*first).as_int();
        auto next = SymEngine::down_cast<const SymEngine::Integer&>(*second).as_int();
        if (!counter.is_null() && !sdfg::symbolic::eq(at(2), sdfg::symbolic::integer(2 * next - base))) {
            return std::nullopt;
        }
        return std::pair<int64_t, int64_t>{base, counter.is_null() ? 0 : next - base};
    };
    for (auto* tasklet : graph.tasklets()) {
        if (tasklet->code() != data_flow::TaskletCode::assign || graph.in_degree(*tasklet) != 1 ||
            graph.out_degree(*tasklet) != 1) {
            return {};
        }
        auto& in = *graph.in_edges(*tasklet).begin();
        auto& out = *graph.out_edges(*tasklet).begin();
        auto source = dynamic_cast<const data_flow::AccessNode*>(&in.src());
        auto target = dynamic_cast<const data_flow::AccessNode*>(&out.dst());
        if (!source || !target || dynamic_cast<const data_flow::ConstantNode*>(source) ||
            dynamic_cast<const types::Scalar*>(&sdfg.type(target->data()))) {
            return {};
        }
        auto from = affine(source->data(), in.subset());
        auto to = affine(target->data(), out.subset());
        if (!from || !to) {
            return {};
        }
        copies.push_back({source->data(), from->first, from->second, target->data(), to->first, to->second, count});
    }
    return copies;
}

/// The element copies the map @p loop consists of, if a datapath cannot run them: an operand is not a float array.
std::vector<ElementCopy> element_copy_nest(
    const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop, const std::set<std::string>& uniforms
) {
    auto map = dynamic_cast<structured_control_flow::Map*>(&loop);
    if (!map || map->root().size() != 1 || !sdfg::symbolic::eq(map->stride(), sdfg::symbolic::one())) {
        return {};
    }
    auto block = dynamic_cast<structured_control_flow::Block*>(&map->root().at(0));
    auto iterations = map->num_iterations();
    if (iterations.is_null()) {
        return {};
    }
    auto count = sdfg::symbolic::expand(iterations);
    auto init = sdfg::symbolic::expand(map->init());
    if (!block || !SymEngine::is_a<SymEngine::Integer>(*count) || !SymEngine::is_a<SymEngine::Integer>(*init)) {
        return {};
    }
    auto copies = element_copies(
        sdfg,
        *block,
        uniforms,
        map->indvar(),
        SymEngine::down_cast<const SymEngine::Integer&>(*init).as_int(),
        SymEngine::down_cast<const SymEngine::Integer&>(*count).as_int()
    );
    bool floats = std::ranges::all_of(copies, [&](auto& copy) {
        return analysis::declaration(sdfg, copy.source)->primitive_type() == types::PrimitiveType::Float &&
               analysis::declaration(sdfg, copy.target)->primitive_type() == types::PrimitiveType::Float;
    });
    return floats ? std::vector<ElementCopy>{} : copies;
}

/// The float scalars @p block computes, if it computes only from constants and float scalars (no memory): a scalar
/// step, which a one-PWORD datapath runs (see emit_scalar_datapath).
std::vector<std::string> scalar_step(const StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& graph = block.dataflow();
    std::vector<std::string> outputs;
    bool computes = false;
    for (auto& element : graph.nodes()) {
        auto* node = &element;
        if (auto access = dynamic_cast<const data_flow::AccessNode*>(node)) {
            if (dynamic_cast<const data_flow::ConstantNode*>(access)) {
                continue;
            }
            auto scalar = dynamic_cast<const types::Scalar*>(&sdfg.type(access->data()));
            if (!scalar || scalar->primitive_type() != types::PrimitiveType::Float) {
                return {};
            }
            if (graph.in_degree(*access) > 0) {
                if (!sdfg.is_transient(access->data())) {
                    return {};
                }
                if (std::ranges::find(outputs, access->data()) == outputs.end()) {
                    outputs.push_back(access->data());
                }
            }
            continue;
        }
        if (dynamic_cast<const data_flow::LibraryNode*>(node) && !dynamic_cast<const math::cmath::CMathNode*>(node)) {
            return {};
        }
        computes = true;
    }
    if (!computes) {
        return {};
    }
    // Only what other blocks read, as a value or in an address, leaves the block.
    std::erase_if(outputs, [&](const std::string& name) {
        bool read = false;
        visitor::for_each_block(const_cast<StructuredSDFG&>(sdfg).root(), [&](structured_control_flow::Block& other) {
            if (&other == &block || read) {
                return;
            }
            for (auto& edge : other.dataflow().edges()) {
                auto source = dynamic_cast<const data_flow::AccessNode*>(&edge.src());
                read |= source && source->data() == name;
                for (auto& index : edge.subset()) {
                    read |= sdfg::symbolic::uses(index, sdfg::symbolic::symbol(name));
                }
            }
        });
        return !read;
    });
    return outputs;
}

/// The C function of arg steps: for each of `problems` problems, Y = argmax or argsort of the `n` elements of X
/// `x_step` apart from `p * x_problem`, written as int32 indices `y_step` apart from `p * y_problem`, or to all 64
/// float lanes of a uniform. argmax takes the first maximum, or the first NaN; argsort sorts stably with NaNs last.
/// NaNs are told by their bits, which no floating-point option folds away.
constexpr const char* ARG_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static double _docc_arg_read(const cfunc_dltensor_t* t, int64_t at, int* nan) {
    *nan = 0;
    if (t->dtype_code == 2 && t->dtype_bits == 32) {
        uint32_t bits = ((const uint32_t*)t->data)[at];
        *nan = (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
        return (double)((const float*)t->data)[at];
    }
    if (t->dtype_code == 0 && t->dtype_bits == 32) return (double)((const int32_t*)t->data)[at];
    return (double)((const int8_t*)t->data)[at];
}

/* Whether element i of the problem at xb sorts before element j: a NaN after every number and the NaNs before it, a
   number after the smaller numbers and the equal ones before it. */
static int _docc_sorts_before(const cfunc_dltensor_t* x, int64_t xb, int64_t x_step, int32_t i, int32_t j) {
    int ni, nj;
    double vi = _docc_arg_read(x, xb + i * x_step, &ni);
    double vj = _docc_arg_read(x, xb + j * x_step, &nj);
    if (ni) return nj && i < j;
    if (nj) return 1;
    return vi < vj || (vi == vj && i < j);
}

static int _docc_arg(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t x, y;
    ctx->api->get_dltensor_arg(ctx, 0, &x);
    ctx->api->get_dltensor_arg(ctx, 1, &y);
    int64_t sort = ctx->api->get_int64_arg(ctx, 2);
    int64_t problems = ctx->api->get_int64_arg(ctx, 3);
    int64_t n = ctx->api->get_int64_arg(ctx, 4);
    int64_t x_problem = ctx->api->get_int64_arg(ctx, 5);
    int64_t x_step = ctx->api->get_int64_arg(ctx, 6);
    int64_t y_problem = ctx->api->get_int64_arg(ctx, 7);
    int64_t y_step = ctx->api->get_int64_arg(ctx, 8);
    int64_t uniform = ctx->api->get_int64_arg(ctx, 9);
    if (ctx->api->has_error(ctx)) return -1;
    int readable = (x.dtype_code == 2 && x.dtype_bits == 32) ||
                   (x.dtype_code == 0 && (x.dtype_bits == 32 || x.dtype_bits == 8));
    int writable = uniform ? (y.dtype_code == 2 && y.dtype_bits == 32) : (y.dtype_code == 0 && y.dtype_bits == 32);
    if (!readable || !writable) return -2;
    int64_t x_bytes = x.dtype_bits / 8, y_bytes = uniform ? 64 * 4 : 4;
    int64_t x_span = problems > 0 ? (problems - 1) * x_problem * x_bytes + _docc_span(n, x_step, x_bytes) : 0;
    int64_t y_span = uniform ? y_bytes : problems > 0 ? (problems - 1) * y_problem * 4 + _docc_span(n, y_step, 4) : 0;
    _docc_flush(x.data, x_span);
    for (int64_t p = 0; p < problems; ++p) {
        int64_t xb = p * x_problem, yb = p * y_problem;
        if (!sort) {
            int64_t best = 0;
            int best_nan;
            double b = _docc_arg_read(&x, xb, &best_nan);
            for (int64_t k = 1; k < n && !best_nan; ++k) {
                int nan;
                double v = _docc_arg_read(&x, xb + k * x_step, &nan);
                if (nan || v > b) {
                    best = k;
                    b = v;
                    best_nan = nan;
                }
            }
            if (uniform) {
                for (int lane = 0; lane < 64; ++lane) ((float*)y.data)[lane] = (float)best;
            } else {
                ((int32_t*)y.data)[yb] = (int32_t)best;
            }
            continue;
        }
        /* A heap sort of the indices in place in y, in the total order of _docc_sorts_before. */
        int32_t* order = (int32_t*)y.data + yb;
#define _DOCC_AT(r) order[(r) * y_step]
        for (int64_t r = 0; r < n; ++r) _DOCC_AT(r) = (int32_t)r;
        for (int64_t size = n, start = n / 2; size > 1;) {
            int64_t root;
            if (start > 0) {
                root = --start;
            } else {
                int32_t last = _DOCC_AT(--size);
                _DOCC_AT(size) = _DOCC_AT(0);
                _DOCC_AT(0) = last;
                root = 0;
            }
            /* Sift the root down the max-heap of the first `size` positions. */
            for (int64_t child; (child = 2 * root + 1) < size; root = child) {
                if (child + 1 < size && _docc_sorts_before(&x, xb, x_step, _DOCC_AT(child), _DOCC_AT(child + 1))) ++child;
                if (!_docc_sorts_before(&x, xb, x_step, _DOCC_AT(root), _DOCC_AT(child))) break;
                int32_t swap = _DOCC_AT(root);
                _DOCC_AT(root) = _DOCC_AT(child);
                _DOCC_AT(child) = swap;
            }
        }
#undef _DOCC_AT
    }
    _docc_flush(y.data, y_span);
    return 0;
}
)";

/// The C function of element copies: target[to + k * to_step] = source[from + k * from_step] for k < count, converting
/// between float32, int32, int8 and int64.
constexpr const char* COPY_ELEMENT_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static int _docc_copy_elements(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t source, target;
    ctx->api->get_dltensor_arg(ctx, 0, &source);
    ctx->api->get_dltensor_arg(ctx, 1, &target);
    int64_t count = ctx->api->get_int64_arg(ctx, 2);
    int64_t from = ctx->api->get_int64_arg(ctx, 3);
    int64_t from_step = ctx->api->get_int64_arg(ctx, 4);
    int64_t to = ctx->api->get_int64_arg(ctx, 5);
    int64_t to_step = ctx->api->get_int64_arg(ctx, 6);
    if (ctx->api->has_error(ctx)) return -1;
    /* The elements at the lowest offsets first, whichever way the steps go. */
    int64_t source_bytes = source.dtype_bits / 8, target_bytes = target.dtype_bits / 8;
    int64_t low_from = from_step < 0 ? from + (count - 1) * from_step : from;
    int64_t low_to = to_step < 0 ? to + (count - 1) * to_step : to;
    _docc_flush((const uint8_t*)source.data + low_from * source_bytes, _docc_span(count, from_step, source_bytes));
    for (int64_t k = 0; k < count; ++k, from += from_step, to += to_step) {
        double value;
        if (source.dtype_code == 2 && source.dtype_bits == 32) value = ((const float*)source.data)[from];
        else if (source.dtype_code == 0 && source.dtype_bits == 32) value = ((const int32_t*)source.data)[from];
        else if (source.dtype_code == 0 && source.dtype_bits == 64) value = (double)((const int64_t*)source.data)[from];
        else if (source.dtype_code == 0 && source.dtype_bits == 8) value = ((const int8_t*)source.data)[from];
        else return -2;
        if (target.dtype_code == 2 && target.dtype_bits == 32) ((float*)target.data)[to] = (float)value;
        else if (target.dtype_code == 0 && target.dtype_bits == 32) ((int32_t*)target.data)[to] = (int32_t)value;
        else if (target.dtype_code == 0 && target.dtype_bits == 8) ((int8_t*)target.data)[to] = (int8_t)value;
        else return -2;
    }
    _docc_flush((uint8_t*)target.data + low_to * target_bytes, _docc_span(count, to_step, target_bytes));
    return 0;
}
)";

/// The element offset C functions compute from their arguments `selector, constant, scale, loop, loop_scale`:
/// constant + scale * (the selector's first lane) + loop_scale * (the trip loop @p loop runs on core 0, if not -1).
/// The next argument, `limit`, is the source's number of elements, outside which they fail the call.
/// The fill the nest @p loop consists of, if it does (see Fill).
std::optional<Fill> fill_nest(const StructuredSDFG& sdfg, structured_control_flow::StructuredLoop& loop) {
    std::vector<structured_control_flow::Map*> levels;
    structured_control_flow::ControlFlowNode* node = &loop;
    while (auto map = dynamic_cast<structured_control_flow::Map*>(node)) {
        levels.push_back(map);
        node = map->root().size() == 1 ? &map->root().at(0) : nullptr;
    }
    auto block = levels.empty() || levels.size() > 2 || levels.back()->root().size() != 1
                     ? nullptr
                     : dynamic_cast<structured_control_flow::Block*>(&levels.back()->root().at(0));
    if (!block || block->dataflow().tasklets().size() != 1 || !block->dataflow().library_nodes().empty()) {
        return std::nullopt;
    }
    auto* tasklet = *block->dataflow().tasklets().begin();
    auto& dataflow = block->dataflow();
    if (tasklet->code() != data_flow::TaskletCode::assign || dataflow.in_degree(*tasklet) != 1 ||
        dataflow.out_degree(*tasklet) != 1) {
        return std::nullopt;
    }
    auto& in = *dataflow.in_edges(*tasklet).begin();
    auto& out = *dataflow.out_edges(*tasklet).begin();
    auto target = dynamic_cast<const data_flow::AccessNode*>(&out.dst());
    auto declared = target ? analysis::declaration(sdfg, target->data()) : nullptr;
    auto* pointer = dynamic_cast<const types::Pointer*>(declared.get());
    auto* element = pointer && pointer->has_pointee_type()
                        ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                        : nullptr;
    if (!element || element->primitive_type() != types::PrimitiveType::Float || out.subset().size() != 1 ||
        !in.subset().empty()) {
        return std::nullopt;
    }
    Fill fill{target->data()};
    if (auto constant = dynamic_cast<const data_flow::ConstantNode*>(&in.src())) {
        fill.constant = std::stod(constant->data());
    } else if (auto scalar = dynamic_cast<const data_flow::AccessNode*>(&in.src());
               scalar && dynamic_cast<const types::Scalar*>(&sdfg.type(scalar->data()))) {
        fill.scalar = scalar->data();
    } else {
        return std::nullopt;
    }
    // index = offset + row_stride * (outer - init) + (inner - init), each loop a fixed number of unit steps.
    auto index = sdfg::symbolic::expand(out.subset()[0]);
    sdfg::symbolic::ExpressionMapping origin;
    for (auto* map : levels) {
        if (!SymEngine::is_a<SymEngine::Integer>(*map->init()) ||
            !SymEngine::is_a<SymEngine::Integer>(*sdfg::symbolic::expand(map->num_iterations())) ||
            !sdfg::symbolic::eq(map->stride(), sdfg::symbolic::one())) {
            return std::nullopt;
        }
        origin[map->indvar()] = map->init();
    }
    auto at = [&](const sdfg::symbolic::ExpressionMapping& point) {
        auto value = sdfg::symbolic::expand(sdfg::symbolic::subs(index, point));
        return SymEngine::is_a<SymEngine::Integer>(*value)
                   ? std::optional<int64_t>(SymEngine::down_cast<const SymEngine::Integer&>(*value).as_int())
                   : std::nullopt;
    };
    auto base = at(origin);
    auto step = [&](structured_control_flow::Map* map) {
        auto next = origin;
        next[map->indvar()] = sdfg::symbolic::add(map->init(), sdfg::symbolic::one());
        auto value = at(next);
        return value && base ? std::optional<int64_t>(*value - *base) : std::nullopt;
    };
    auto inner = step(levels.back());
    auto iterations = [](structured_control_flow::Map* map) {
        return SymEngine::down_cast<const SymEngine::Integer&>(*sdfg::symbolic::expand(map->num_iterations())).as_int();
    };
    if (!base || *base < 0 || !inner || *inner < 1) {
        return std::nullopt;
    }
    // A single loop striding over rows fills a column, one element per row.
    if (levels.size() == 1 && *inner > 1) {
        fill.offset = *base;
        fill.rows = iterations(levels.back());
        fill.row_stride = *inner;
        fill.count = 1;
        auto column = sdfg::symbolic::add(
            sdfg::symbolic::integer(*base),
            sdfg::symbolic::mul(sdfg::symbolic::integer(*inner), sdfg::symbolic::sub(levels.back()->indvar(), levels.back()->init()))
        );
        return sdfg::symbolic::eq(sdfg::symbolic::expand(column), index) ? std::optional<Fill>(fill) : std::nullopt;
    }
    if (inner != 1) {
        return std::nullopt;
    }
    fill.offset = *base;
    fill.count = iterations(levels.back());
    sdfg::symbolic::Expression rebuilt =
        sdfg::symbolic::add(sdfg::symbolic::integer(*base), sdfg::symbolic::sub(levels.back()->indvar(), levels.back()->init()));
    if (levels.size() == 2) {
        auto stride = step(levels.front());
        if (!stride || *stride < fill.count) {
            return std::nullopt;
        }
        fill.rows = iterations(levels.front());
        fill.row_stride = *stride;
        rebuilt = sdfg::symbolic::add(
            rebuilt,
            sdfg::symbolic::mul(sdfg::symbolic::integer(*stride), sdfg::symbolic::sub(levels.front()->indvar(), levels.front()->init()))
        );
    }
    if (!sdfg::symbolic::eq(sdfg::symbolic::expand(rebuilt), index) || fill.count < 1 || fill.rows < 1) {
        return std::nullopt;
    }
    return fill;
}

/// The C function of fills: stores the first lane of `value` into `rows` runs of `count` floats of `target`,
/// `row_stride` apart from `offset`, which the code generator keeps within the buffer.
constexpr const char* FILL_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static int _docc_fill(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t target, value;
    ctx->api->get_dltensor_arg(ctx, 0, &target);
    ctx->api->get_dltensor_arg(ctx, 1, &value);
    int64_t offset = ctx->api->get_int64_arg(ctx, 2);
    int64_t rows = ctx->api->get_int64_arg(ctx, 3);
    int64_t row_stride = ctx->api->get_int64_arg(ctx, 4);
    int64_t count = ctx->api->get_int64_arg(ctx, 5);
    if (ctx->api->has_error(ctx)) return -1;
    _docc_flush(value.data, sizeof(float));
    float v = ((const float*)value.data)[0];
    float* d = (float*)target.data + offset;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t k = 0; k < count; ++k) d[r * row_stride + k] = v;
    }
    _docc_flush(d, rows > 0 && count > 0 ? ((rows - 1) * row_stride + count) * (int64_t)sizeof(float) : 0);
    return 0;
}
)";

/// Cache maintenance for the C functions: DMAs and datapaths read and write memory behind the RISC-V's data cache, so
/// a function writes back and drops the lines it reads before reading them and those it writes after writing them.
/// The step is at most the line size; a range of more lines than flushing the whole cache costs flushes it whole.
constexpr const char* CACHE_SOURCE = R"(
#ifndef DOCC_CACHE
#define DOCC_CACHE
#include <stdint.h>
#include <cache.h>

static void _docc_flush(const void* data, int64_t bytes) {
    if (bytes <= 0) return;
    if (bytes > 4096) {
        dcache_flush();
        return;
    }
    uintptr_t end = (uintptr_t)data + (uintptr_t)bytes;
    for (uintptr_t line = (uintptr_t)data & ~(uintptr_t)15; line < end; line += 16) dcache_flush_line(line);
}

/* The bytes from the first to the last of `count` elements of `size` bytes, `step` elements apart. */
static int64_t _docc_span(int64_t count, int64_t step, int64_t size) {
    if (count <= 0) return 0;
    return ((count - 1) * (step < 0 ? -step : step) + 1) * size;
}
#endif
)";

/// Reports @p code, unless an earlier report did, in the module's status output, which the host checks after the
/// run (see `_docc_status` in docc.axelera.device). Failing a C function instead fails the kernel and leaves the card
/// unusable until its firmware is reloaded, so a function that cannot do its work reports and does something safe.
constexpr const char* REPORT_SOURCE = R"(
#ifndef DOCC_REPORT
#define DOCC_REPORT
#include <cache.h>

static void _docc_report(cfunc_ctx_t* ctx, int index, float code) {
    cfunc_dltensor_t status;
    ctx->api->get_dltensor_arg(ctx, index, &status);
    if (ctx->api->has_error(ctx)) return;
    float* lanes = (float*)status.data;
    _docc_flush(lanes, 64 * sizeof(float));
    if (lanes[0] == 0.0f) {
        for (int lane = 0; lane < 64; ++lane) lanes[lane] = code;
    }
    _docc_flush(lanes, 64 * sizeof(float));
}

static int _docc_status_reset(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t status;
    ctx->api->get_dltensor_arg(ctx, 0, &status);
    if (ctx->api->has_error(ctx)) return -1;
    float* lanes = (float*)status.data;
    for (int lane = 0; lane < 64; ++lane) lanes[lane] = 0.0f;
    _docc_flush(lanes, 64 * sizeof(float));
    return 0;
}
#endif
)";

/// The output the C functions report into, in the status codes docc.axelera.device explains.
constexpr const char* STATUS = "_docc_status";

constexpr const char* SELECTED_OFFSET_SOURCE = R"(
#ifndef DOCC_SELECTED_OFFSET
#define DOCC_SELECTED_OFFSET
#include <stdint.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
extern int64_t _docc_loop_trip_c0[@LOOPS@] __attribute__((weak));
#pragma clang diagnostic pop

static int64_t _docc_selected_offset(cfunc_ctx_t* ctx, int first) {
    cfunc_dltensor_t selector;
    ctx->api->get_dltensor_arg(ctx, first, &selector);
    int64_t offset = ctx->api->get_int64_arg(ctx, first + 1);
    int64_t scale = ctx->api->get_int64_arg(ctx, first + 2);
    int64_t loop = ctx->api->get_int64_arg(ctx, first + 3);
    int64_t loop_scale = ctx->api->get_int64_arg(ctx, first + 4);
    if (scale != 0) {
        _docc_flush(selector.data, sizeof(float));
        offset += scale * (int64_t)((const float*)selector.data)[0];
    }
    if (loop >= 0 && loop < @LOOPS@ && _docc_loop_trip_c0) offset += loop_scale * _docc_loop_trip_c0[loop];
    return offset;
}
#endif
)";

/// The C function of tile copies in replayed loops, with @CORE@ for the core: moves `rows` rows of `width` elements of
/// `bytes` bytes between `global` and `local`, into `local` if `in`, each side from its offset in steps of its row
/// stride, in elements. The global offset adds scale times the current trip of up to three replayed loops (a loop
/// number of MAX_LOOPS or more adds nothing). The DMA engine moves whole 64-byte blocks between 64-byte aligned addresses
/// only (it truncates the rest without failing), at most 32 per list: it moves a row's blocks, and the core the bytes
/// before and after them, or shifts a row it moved whole into the row's padding down to its start; the core copies
/// other rows itself.
constexpr const char* TILE_COPY_SOURCE = R"(
#include <stdint.h>
#include <cache.h>
#include <dma.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-attributes"
extern int64_t _docc_loop_trip_c@CORE@[@LOOPS@] __attribute__((weak));
#pragma clang diagnostic pop

#ifndef DOCC_TILE_COPY
#define DOCC_TILE_COPY
/* Copies `size` bytes by the core, reading behind its cache and writing back through it. */
static void _docc_copy_bytes(const uint8_t* s, uint8_t* d, uint64_t size) {
    if (size == 0) return;
    _docc_flush(s, (int64_t)size);
    if ((((uintptr_t)s | (uintptr_t)d | size) & 7) == 0) {
        for (uint64_t w = 0; w < size / 8; ++w) ((uint64_t*)d)[w] = ((const uint64_t*)s)[w];
    } else if ((((uintptr_t)s | (uintptr_t)d | size) & 3) == 0) {
        for (uint64_t w = 0; w < size / 4; ++w) ((uint32_t*)d)[w] = ((const uint32_t*)s)[w];
    } else {
        for (uint64_t b = 0; b < size; ++b) d[b] = s[b];
    }
    _docc_flush(d, (int64_t)size);
}

/* Moves the `size` bytes the DMA put `shifts[i]` bytes past the start of `rows[i]` down to it. */
static int _docc_shift_rows(uint8_t** rows, const uint64_t* shifts, int count, uint64_t size) {
    for (int i = 0; i < count; ++i) {
        _docc_flush(rows[i], (int64_t)(size + shifts[i]));
        _docc_copy_bytes(rows[i] + shifts[i], rows[i], size);
    }
    return 0;
}
/* The body of every core's tile copy, at the trips of the core's replayed loops. */
static int _docc_tile_copy(cfunc_ctx_t* ctx, const int64_t* trips) {
    cfunc_dltensor_t global, local;
    ctx->api->get_dltensor_arg(ctx, 0, &global);
    ctx->api->get_dltensor_arg(ctx, 1, &local);
    uint64_t in = ctx->api->get_uint64_arg(ctx, 2);
    int64_t rows = ctx->api->get_int64_arg(ctx, 3);
    int64_t width = ctx->api->get_int64_arg(ctx, 4);
    int64_t bytes = ctx->api->get_int64_arg(ctx, 5);
    int64_t global_offset = ctx->api->get_int64_arg(ctx, 6);
    int64_t global_stride = ctx->api->get_int64_arg(ctx, 7);
    int64_t local_offset = ctx->api->get_int64_arg(ctx, 8);
    int64_t local_stride = ctx->api->get_int64_arg(ctx, 9);
    for (int k = 0; k < 3; ++k) {
        uint64_t loop = ctx->api->get_uint64_arg(ctx, 10 + 2 * k);
        int64_t scale = ctx->api->get_int64_arg(ctx, 11 + 2 * k);
        if (loop < @LOOPS@ && trips) global_offset += scale * trips[loop];
    }
    if (ctx->api->has_error(ctx) || bytes < 1 || rows < 0 || width < 0) return -1;
    uint64_t size = (uint64_t)(width * bytes);
    /* Datapaths read a row's last PWORD whole: a copy in owns the lanes past the tile's in it, which it zeroes. */
    int64_t pad = (64 - (local_offset + width) % 64) % 64;
    uint64_t room = in ? size + (uint64_t)(pad * bytes) : size;
    /* Rows whose DMA lands `shift` bytes past their start, which the core moves down once the list is done. */
    uint8_t* shifted[32];
    uint64_t shifts[32];
    int listed = 0, pending = 0;
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* g = (uint8_t*)global.data + (global_offset + r * global_stride) * bytes;
        uint8_t* l = (uint8_t*)local.data + (local_offset + r * local_stride) * bytes;
        uint8_t* s = in ? g : l;
        uint8_t* d = in ? l : g;
        uint64_t phase = (uintptr_t)s & 63;
        /* Where both sides share their lane in a 64-byte block, the core copies up to the next block and the DMA the
           blocks from there: a copy in rounds its last block up into the row's padding, a copy out leaves it to the
           core. A copy in from a block's middle into a block's start moves the source's blocks whole into the row,
           which holds them in its padding, and shifts them down. Global buffers are whole PWORDs: blocks stay within. */
        uint64_t head = 0, dma = 0, shift = 0;
        if (((uintptr_t)d & 63) == phase) {
            head = (64 - phase) & 63;
            if (head > size) head = size;
            dma = in && ((size - head + 63) & ~(uint64_t)63) <= room - head ? (size - head + 63) & ~(uint64_t)63
                                                                           : (size - head) & ~(uint64_t)63;
        } else if (in && ((uintptr_t)d & 63) == 0 && ((phase + size + 63) & ~(uint64_t)63) <= room) {
            dma = (phase + size + 63) & ~(uint64_t)63;
            shift = phase;
        }
        if (dma > 0) {
            if (listed == 32) {
                if (dma_ll_start(0) != DMA_STATUS_OK || dma_poll(0) != DMA_STATUS_OK) return -1;
                if (_docc_shift_rows(shifted, shifts, pending, size) != 0) return -1;
                listed = pending = 0;
            }
            if (dma_ll_append((uintptr_t)(s + head - shift), (uintptr_t)(d + head), dma, 0) != DMA_STATUS_OK) return -1;
            ++listed;
            if (shift > 0) {
                shifted[pending] = d;
                shifts[pending++] = shift;
            }
        }
        if (shift > 0) continue;
        uint64_t moved = dma > size - head ? size - head : dma;
        _docc_copy_bytes(s, d, head);
        _docc_copy_bytes(s + head + moved, d + head + moved, size - head - moved);
    }
    if (listed > 0 && (dma_ll_start(0) != DMA_STATUS_OK || dma_poll(0) != DMA_STATUS_OK)) return -1;
    if (_docc_shift_rows(shifted, shifts, pending, size) != 0) return -1;
    if (in && pad > 0) {
        for (int64_t r = 0; r < rows; ++r) {
            uint8_t* p = (uint8_t*)local.data + (local_offset + r * local_stride + width) * bytes;
            for (int64_t b = 0; b < pad * bytes; ++b) p[b] = 0;
            _docc_flush(p, pad * bytes);
        }
    }
    return 0;
}
#endif

static int _docc_tile_copy_c@CORE@(cfunc_ctx_t* ctx) {
    return _docc_tile_copy(ctx, _docc_loop_trip_c@CORE@);
}
)";

/// The C function of indexed copies: copies `elements` elements, of 8, 16 or 32 bits like `target`'s, from `source` at
/// the selected offset (see SELECTED_OFFSET_SOURCE) to the start of `target`.
constexpr const char* INDEXED_COPY_SOURCE = R"(
#include <stdint.h>
#include <cache.h>
#include <dma.h>

static int _docc_indexed_copy(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t source, target;
    ctx->api->get_dltensor_arg(ctx, 0, &source);
    ctx->api->get_dltensor_arg(ctx, 1, &target);
    int64_t limit = ctx->api->get_int64_arg(ctx, 8);
    int64_t elements = ctx->api->get_int64_arg(ctx, 9);
    if (ctx->api->has_error(ctx) || source.dtype_bits != target.dtype_bits) return -1;
    if (target.dtype_bits != 8 && target.dtype_bits != 16 && target.dtype_bits != 32) return -1;
    int64_t bytes = target.dtype_bits / 8;
    int64_t offset = _docc_selected_offset(ctx, 3);
    if (ctx->api->has_error(ctx)) return -1;
    if (offset < 0 || offset > limit - elements) {
        _docc_report(ctx, 2, 2.0f);
        return 0;
    }
    const uint8_t* s = (const uint8_t*)source.data + offset * bytes;
    uint8_t* d = (uint8_t*)target.data;
    /* The DMA engine moves the block, behind the cache, which holds no line the functions wrote and did not write
       back, if it is whole 64-byte blocks at 64-byte aligned addresses (it truncates others without failing); the
       core copies it byte by byte otherwise. */
    uint64_t size = (uint64_t)(elements * bytes);
    if ((((uintptr_t)s | (uintptr_t)d | size) & 63) != 0 || dma_start((uintptr_t)s, (uintptr_t)d, size, 0) != DMA_STATUS_OK ||
        dma_poll(0) != DMA_STATUS_OK) {
        _docc_flush(s, elements * bytes);
        for (int64_t k = 0; k < elements * bytes; ++k) d[k] = s[k];
        _docc_flush(d, elements * bytes);
    }
    return 0;
}
)";

/// The C function of row spreads: writes `count` floats of `source`, from `first`, each into all 64 lanes of its own
/// PWORD of `target`, a vector of results per row. The floats are `step` apart: 1, or 64 if `source` holds results
/// per row already, whose lane 0 holds the element.
constexpr const char* ROW_SPREAD_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static int _docc_row_spread(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t source, target;
    ctx->api->get_dltensor_arg(ctx, 0, &source);
    ctx->api->get_dltensor_arg(ctx, 1, &target);
    int64_t first = ctx->api->get_int64_arg(ctx, 2);
    int64_t count = ctx->api->get_int64_arg(ctx, 3);
    int64_t step = ctx->api->get_int64_arg(ctx, 4);
    if (ctx->api->has_error(ctx) || source.dtype_bits != 32 || target.dtype_bits != 32 || step < 1) return -1;
    const float* s = (const float*)source.data + first * step;
    float* d = (float*)target.data;
    _docc_flush(s, ((count - 1) * step + 1) * (int64_t)sizeof(float));
    for (int64_t k = 0; k < count; ++k) {
        for (int lane = 0; lane < 64; ++lane) d[k * 64 + lane] = s[k * step];
    }
    _docc_flush(d, count * 64 * (int64_t)sizeof(float));
    return 0;
}
)";

/// The C function of lane gathers on the RISC-V: each of `rows` rows of `target`, `target_row` floats long, takes runs
/// of consecutive lanes from the same row of `source`, `source_row` floats long: run k copies `length_k` lanes from
/// lane `from_k` to lane `to_k`.
constexpr const char* LANE_GATHER_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static int _docc_lane_gather(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t source, target;
    ctx->api->get_dltensor_arg(ctx, 0, &source);
    ctx->api->get_dltensor_arg(ctx, 1, &target);
    int64_t rows = ctx->api->get_int64_arg(ctx, 2);
    int64_t source_row = ctx->api->get_int64_arg(ctx, 3);
    int64_t target_row = ctx->api->get_int64_arg(ctx, 4);
    int64_t runs = ctx->api->get_int64_arg(ctx, 5);
    int64_t to[4], from[4], length[4];
    for (int k = 0; k < 4; ++k) {
        to[k] = ctx->api->get_int64_arg(ctx, 6 + 3 * k);
        from[k] = ctx->api->get_int64_arg(ctx, 7 + 3 * k);
        length[k] = ctx->api->get_int64_arg(ctx, 8 + 3 * k);
    }
    if (ctx->api->has_error(ctx) || source.dtype_bits != 32 || target.dtype_bits != 32 || runs > 4) return -1;
    const float* s = (const float*)source.data;
    float* d = (float*)target.data;
    _docc_flush(s, rows * source_row * (int64_t)sizeof(float));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t k = 0; k < runs; ++k) {
            for (int64_t i = 0; i < length[k]; ++i) d[r * target_row + to[k] + i] = s[r * source_row + from[k] + i];
        }
    }
    _docc_flush(d, rows * target_row * (int64_t)sizeof(float));
    return 0;
}
)";

/// The runs of consecutive source lanes @p selection picks, as (first target lane, first source lane, length).
std::vector<std::array<int64_t, 3>> lane_runs(const std::vector<int64_t>& selection) {
    std::vector<std::array<int64_t, 3>> runs;
    for (size_t t = 0; t < selection.size(); ++t) {
        if (!runs.empty() && runs.back()[1] + runs.back()[2] == selection[t]) {
            ++runs.back()[2];
        } else {
            runs.push_back({static_cast<int64_t>(t), selection[t], 1});
        }
    }
    return runs;
}

/// Whether the RISC-V runs @p gather: when its one-hot weights, which the IMC loads for the swizzle, outweigh the rows
/// it moves, as for a single token's rotate_half, and its lanes come from few runs.
bool gather_on_riscv(const library_nodes::LaneGatherNode& gather) {
    auto weights = gather.source_row() * gather.target_row() * 16;
    auto moved = gather.rows() * (gather.source_row() + gather.target_row()) * 4;
    return moved < weights && lane_runs(gather.selection()).size() <= 4;
}

/// The C function of indexed stores, the mirror of indexed copies: copies `elements` elements, of 8, 16 or 32 bits,
/// from the block `target`, from its element `block`, to `source` at the selected offset. The selected array takes the
/// first place, as in every selected call, so that `limit` bounds the offset in it.
constexpr const char* INDEXED_STORE_SOURCE = R"(
#include <stdint.h>
#include <cache.h>
#include <dma.h>

static int _docc_indexed_store(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t array, block;
    ctx->api->get_dltensor_arg(ctx, 0, &array);
    ctx->api->get_dltensor_arg(ctx, 1, &block);
    int64_t limit = ctx->api->get_int64_arg(ctx, 8);
    int64_t elements = ctx->api->get_int64_arg(ctx, 9);
    int64_t first = ctx->api->get_int64_arg(ctx, 10);
    if (ctx->api->has_error(ctx) || array.dtype_bits != block.dtype_bits) return -1;
    if (block.dtype_bits != 8 && block.dtype_bits != 16 && block.dtype_bits != 32) return -1;
    int64_t bytes = block.dtype_bits / 8;
    int64_t offset = _docc_selected_offset(ctx, 3);
    if (ctx->api->has_error(ctx)) return -1;
    if (offset < 0 || offset > limit - elements) {
        _docc_report(ctx, 2, 2.0f);
        return 0;
    }
    const uint8_t* s = (const uint8_t*)block.data + first * bytes;
    uint8_t* d = (uint8_t*)array.data + offset * bytes;
    /* The DMA engine moves the block, behind the cache, which holds no line the functions wrote and did not write
       back. It writes whole PWORDs, though, as one for a row's scale: the core copies blocks that are not whole
       PWORDs at a PWORD's start byte by byte, and those the engine refuses. */
    int whole = (elements * bytes) % 256 == 0 && (uintptr_t)d % 256 == 0;
    if (!whole || dma_start((uintptr_t)s, (uintptr_t)d, (uint64_t)(elements * bytes), 0) != DMA_STATUS_OK || dma_poll(0) != DMA_STATUS_OK) {
        _docc_flush(s, elements * bytes);
        for (int64_t k = 0; k < elements * bytes; ++k) d[k] = s[k];
        _docc_flush(d, elements * bytes);
    }
    return 0;
}
)";

/// The C function of scalar loads: reads element `offset` of `source` (an integer or float array) and writes it, as a
/// float, to all 64 lanes of `target`.
constexpr const char* LOAD_SCALAR_SOURCE = R"(
#include <stdint.h>
#include <cache.h>

static int _docc_load_scalar(cfunc_ctx_t* ctx) {
    cfunc_dltensor_t source, target;
    ctx->api->get_dltensor_arg(ctx, 0, &source);
    ctx->api->get_dltensor_arg(ctx, 1, &target);
    if (ctx->api->has_error(ctx)) return -1;
    int64_t offset = _docc_selected_offset(ctx, 3);
    int64_t limit = ctx->api->get_int64_arg(ctx, 8);
    if (ctx->api->has_error(ctx)) return -1;
    float value = 0.0f;
    if (offset < 0 || offset >= limit) {
        _docc_report(ctx, 2, 1.0f);
        offset = -1;
    }
    if (offset >= 0) _docc_flush((const uint8_t*)source.data + offset * (source.dtype_bits / 8), source.dtype_bits / 8);
    if (offset < 0) {
        /* Out of bounds: nothing is read, and the scalar is 0. */
    } else if (source.dtype_code == 2 && source.dtype_bits == 32) value = ((const float*)source.data)[offset];
    else if (source.dtype_code == 0 && source.dtype_bits == 64) value = (float)((const int64_t*)source.data)[offset];
    else if (source.dtype_code == 0 && source.dtype_bits == 32) value = (float)((const int32_t*)source.data)[offset];
    else if (source.dtype_code == 0 && source.dtype_bits == 8) value = (float)((const int8_t*)source.data)[offset];
    else return -2;
    float* lanes = (float*)target.data;
    for (int lane = 0; lane < 64; ++lane) lanes[lane] = value;
    _docc_flush(lanes, 64 * sizeof(float));
    return 0;
}
)";

/// True if @p block only allocates or frees transients, which the module allocates as buffers itself.
bool manages_transients(const StructuredSDFG& sdfg, structured_control_flow::Block& block) {
    auto& dataflow = block.dataflow();
    if (dataflow.library_nodes().empty()) {
        return false;
    }
    for (auto& node : dataflow.nodes()) {
        if (dynamic_cast<const stdlib::MallocNode*>(&node) || dynamic_cast<const stdlib::FreeNode*>(&node)) {
            continue;
        }
        auto access = dynamic_cast<const data_flow::AccessNode*>(&node);
        if (!access || dynamic_cast<const data_flow::ConstantNode*>(access) || !sdfg.is_transient(access->data())) {
            return false;
        }
    }
    return true;
}


} // namespace

AxScriptCodeGenerator::AxScriptCodeGenerator(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    sdfg::codegen::InstrumentationPlan& instrumentation_plan,
    sdfg::codegen::ArgCapturePlan& arg_capture_plan,
    std::shared_ptr<sdfg::codegen::CodeSnippetFactory> library_snippet_factory,
    const std::string& externals_prefix
)
    : CodeGenerator(
          sdfg,
          analysis_manager,
          instrumentation_plan,
          arg_capture_plan,
          std::move(library_snippet_factory),
          externals_prefix
      ),
      language_extension_(sdfg, externals_prefix) {
    language_extension_.set_generation(arch(analysis_manager.options()));
    if (!instrumentation_plan.is_empty() || !arg_capture_plan.is_empty()) {
        legality::unsupported("instrumentation and argument capture");
    }
}

namespace {

/// The lane gather that @p block consists of, if it does.
const library_nodes::LaneGatherNode* lane_gather(structured_control_flow::Block& block) {
    auto nodes = block.dataflow().library_nodes();
    return nodes.size() == 1 ? dynamic_cast<const library_nodes::LaneGatherNode*>(*nodes.begin()) : nullptr;
}

} // namespace

std::string AxScriptCodeGenerator::state_rows(const std::string& name) {
    return "_docc_state_rows_" + name;
}

void AxScriptCodeGenerator::find_state_arguments() {
    auto& arguments =
        analysis_manager_.get<sdfg::analysis::ArgumentsAnalysis>().arguments(analysis_manager_, sdfg_.root());
    auto input_only = [&](const std::string& name) {
        auto found = arguments.find(name);
        return found != arguments.end() && found->second.is_explicit_input && !found->second.is_output;
    };
    // Scalars loaded at the top level from a fixed element of an input the host passes, which the host can read too.
    std::map<std::string, std::pair<std::string, int64_t>> host_scalars;
    std::set<std::string> loaded;
    std::map<std::string, std::vector<StateUpdate>> updates;
    std::set<std::string> rejected;
    std::set<std::string> device_state;
    if (auto it = sdfg_.metadata().find(std::string(DEVICE_STATE)); it != sdfg_.metadata().end()) {
        std::stringstream names(it->second);
        for (std::string name; std::getline(names, name, ',');) {
            device_state.insert(name);
        }
    }
    auto& root = sdfg_.root();
    for (size_t i = 0; i < root.size(); ++i) {
        auto block = dynamic_cast<structured_control_flow::Block*>(&root.at(i));
        if (!block) {
            continue;
        }
        if (auto loads = scalar_loads(sdfg_, *block); !loads.empty()) {
            for (auto& load : loads) {
                loaded.insert(load.target);
                if (auto offset = sdfg::symbolic::constant(load.offset); offset && input_only(load.source)) {
                    host_scalars[load.target] = {load.source, *offset};
                }
            }
            continue;
        }
        auto copy = indexed_copy(sdfg_, *block, loaded);
        if (!copy || !copy->store || !sdfg_.is_argument(copy->target)) {
            continue;
        }
        if (device_state.contains(copy->target)) {
            // Its stores stay on the device: no rows to return, at any offset the RISC-V computes.
            updates[copy->target].push_back(StateUpdate{block, copy->source, 0, copy->elements, 0, 0, "", 0, 0});
            continue;
        }
        // offset = constant + scale * scalar, in whole PWORDs on both sides, so that a DMA returns the block.
        auto offset = sdfg::symbolic::expand(copy->offset);
        auto symbols = SymEngine::free_symbols(*offset);
        auto scalar = symbols.size() == 1
                          ? SymEngine::rcp_static_cast<const SymEngine::Symbol>(*symbols.begin())->get_name()
                          : std::string();
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        auto found = host_scalars.find(scalar);
        auto decomposed = scalar.empty() ? sdfg::symbolic::AffineDecomposition::failure()
                                         : sdfg::symbolic::affine_decomposition(offset, sdfg::symbolic::symbol(scalar));
        auto constant = sdfg::symbolic::constant(decomposed.offset);
        auto scale = sdfg::symbolic::constant(decomposed.coeff);
        if (found == host_scalars.end() || !constant || !scale || copy->elements % lanes != 0 ||
            copy->block_offset % lanes != 0) {
            rejected.insert(copy->target);
            continue;
        }
        updates[copy->target].push_back(
            StateUpdate{
                block,
                copy->source,
                copy->block_offset,
                copy->elements,
                *constant,
                *scale,
                found->second.first,
                found->second.second,
                0,
            }
        );
    }
    // Every write of the argument must be one of those stores, and it must also be read: an argument only written is
    // an output.
    auto& users = analysis_manager_.get<sdfg::analysis::Users>();
    for (auto& [name, stores] : updates) {
        auto argument = arguments.find(name);
        if (rejected.contains(name) || argument == arguments.end() || !argument->second.is_explicit_input ||
            !argument->second.is_output) {
            continue;
        }
        bool only_stores = std::ranges::all_of(users.uses(name), [&](auto* user) {
            if (user->use() != sdfg::analysis::WRITE) {
                return user->use() == sdfg::analysis::READ;
            }
            auto access = dynamic_cast<data_flow::AccessNode*>(user->element());
            return access && std::ranges::any_of(stores, [&](auto& store) {
                       return &access->get_parent() == &store.block->dataflow();
                   });
        });
        if (!only_stores) {
            continue;
        }
        int64_t row = 0;
        for (auto& store : stores) {
            store.row = row;
            row += store.elements;
        }
        if (device_state.contains(name)) {
            state_updates_[name] = {};
            device_state_.insert(name);
            continue;
        }
        state_updates_[name] = stores;
    }
}

void AxScriptCodeGenerator::split_readwrite_arguments() {
    const std::string snapshots = ARGUMENT_SNAPSHOTS;
    if (auto found = sdfg_.metadata().find(snapshots); found != sdfg_.metadata().end()) {
        auto saved = nlohmann::json::parse(found->second);
        input_sources_ = saved.at("sources").get<std::map<std::string, std::string>>();
        initialized_outputs_ = saved.at("initialized").get<std::set<std::string>>();
    }
    {
        // A fill leaving gaps between its runs (a column) returns the caller's values in them: its argument starts as
        // a copy of them.
        builder::StructuredSDFGBuilder fills(sdfg_);
        std::vector<structured_control_flow::StructuredLoop*> loops;
        for (auto* loop : analysis_manager_.get<sdfg::analysis::LoopAnalysis>().loops()) {
            if (auto structured = dynamic_cast<structured_control_flow::StructuredLoop*>(loop)) {
                loops.push_back(structured);
            }
        }
        for (auto* loop : loops) {
            auto fill = fill_nest(sdfg_, *loop);
            if (!fill || fill->rows < 2 || fill->row_stride == fill->count || !sdfg_.is_argument(fill->target) ||
                initialized_outputs_.contains(fill->target)) {
                continue;
            }
            auto snapshot = fills.find_new_name("_fill_initial_output");
            fills.add_container(snapshot, *analysis::declaration(sdfg_, fill->target));
            input_sources_[snapshot] = fill->target;
            initialized_outputs_.insert(fill->target);
        }
        // An exact copy out of a tile overlays its rectangle on the PWORDs around it, which it reads from its argument
        // (see ProgramEmitter): the argument returns the caller's values there and wherever no tile lands.
        std::set<std::string> overlaid;
        visitor::for_each_block(sdfg_.root(), [&](structured_control_flow::Block& block) {
            for (auto* node : block.dataflow().library_nodes()) {
                auto* copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(node);
                if (!copy || copy->direction() != sdfg::tiles::CopyDirection::Out) {
                    continue;
                }
                auto target = analysis::operand(block, *copy, "_dst");
                if (sdfg_.is_argument(target) && analysis::needs_exact_copy(copy->plan().src)) {
                    overlaid.insert(target);
                }
            }
        });
        for (auto& target : overlaid) {
            if (initialized_outputs_.contains(target)) {
                continue;
            }
            auto snapshot = fills.find_new_name("_tile_initial_output");
            fills.add_container(snapshot, *analysis::declaration(sdfg_, target));
            input_sources_[snapshot] = target;
            initialized_outputs_.insert(target);
        }
    }
    auto& arguments =
        analysis_manager_.get<sdfg::analysis::ArgumentsAnalysis>().arguments(analysis_manager_, sdfg_.root());
    auto& users = analysis_manager_.get<sdfg::analysis::Users>();
    // Sequential loops at the top level and nested in them; a read in one that writes the argument may follow a write.
    std::vector<structured_control_flow::For*> sequential;
    std::function<void(structured_control_flow::Sequence&)> find_loops = [&](structured_control_flow::Sequence& seq) {
        for (size_t i = 0; i < seq.size(); ++i) {
            if (auto loop = dynamic_cast<structured_control_flow::For*>(&seq.at(i))) {
                sequential.push_back(loop);
                find_loops(loop->root());
            }
        }
    };
    find_loops(sdfg_.root());
    builder::StructuredSDFGBuilder builder(sdfg_);
    for (auto& name : sdfg_.arguments()) {
        // Updated in place, in the device's own copy of it.
        if (state_updates_.contains(name)) {
            continue;
        }
        if (std::ranges::any_of(input_sources_, [&](const auto& snapshot) {
                return snapshot.second == name;
            })) {
            // A schedule already reads the initial values from a snapshot. Reads it left on the argument itself, such
            // as a sequential loop's after the previous iteration wrote it, need the output to start with those values.
            if (users.num_reads(name) > 0) {
                initialized_outputs_.insert(name);
            }
            continue;
        }
        auto argument = arguments.find(name);
        if (argument == arguments.end() || !argument->second.is_explicit_input || !argument->second.is_output) {
            continue;
        }
        std::vector<data_flow::AccessNode*> reads;
        bool overwritten = false;
        for (auto* user : users.uses(name)) {
            if (user->use() == sdfg::analysis::WRITE) {
                overwritten = true;
                continue;
            }
            if (user->use() != sdfg::analysis::READ) {
                legality::unsupported("aliased read/write argument " + name);
            }
            auto* access = dynamic_cast<data_flow::AccessNode*>(user->element());
            if (!access || users.has_user(name, access, sdfg::analysis::WRITE)) {
                legality::unsupported("mixed read/write access to argument " + name);
            }
            for (auto& edge : access->get_parent().out_edges(*access)) {
                if (auto* library = dynamic_cast<data_flow::LibraryNode*>(&edge.dst())) {
                    auto pointer = library->pointer_access_type(edge);
                    if (pointer && pointer->may_contain_writes()) {
                        legality::unsupported("mixed read/write pointer to argument " + name);
                    }
                }
            }
            if (overwritten || std::ranges::any_of(sequential, [&](auto* loop) {
                    sdfg::analysis::UsersView body(users, loop->root());
                    return body.contains(*user) && !body.writes(name).empty();
                })) {
                initialized_outputs_.insert(name);
            } else {
                reads.push_back(access);
            }
        }
        auto input = builder.find_new_name(name + "_input");
        builder.add_container(input, *analysis::declaration(sdfg_, name));
        for (auto* access : reads) {
            access->data(input);
        }
        input_sources_[input] = name;
    }
    if (!input_sources_.empty()) {
        sdfg_.add_metadata(
            snapshots, nlohmann::json{{"sources", input_sources_}, {"initialized", initialized_outputs_}}.dump()
        );
        analysis_manager_.invalidate_all();
    }
}

void AxScriptCodeGenerator::collect_datapaths() {
    collect_steps(sdfg_.root(), datapaths_);
    row_results_ = analysis::row_results(sdfg_, analysis_manager_);
    register_values_ = analysis::register_values(sdfg_, analysis_manager_);
    for (auto& name : row_results_) {
        language_extension_.add_row_results(name);
    }
}

void AxScriptCodeGenerator::check_program_steps(structured_control_flow::Sequence& sequence) {
    for (size_t i = 0; i < sequence.size(); ++i) {
        // The pieces of the program's cores (see MapPieces) each hold steps.
        if (auto* branches = dynamic_cast<structured_control_flow::IfElse*>(&sequence.at(i))) {
            for (size_t b = 0; b < branches->size(); ++b) {
                check_program_steps(branches->at(b).first);
            }
            continue;
        }
        if (auto* inner = dynamic_cast<structured_control_flow::Sequence*>(&sequence.at(i))) {
            check_program_steps(*inner);
            continue;
        }
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(i));
        if (!loop || loop->schedule_type().value() == ScheduleType_Axelera::value()) {
            continue;
        }
        // A loop the scheduler gave the cores to replay runs as often as it counts (see ScheduleType_AxeleraReplay).
        if (ScheduleType_AxeleraReplay::is(loop->schedule_type())) {
            auto count = sdfg::symbolic::constant(sdfg::symbolic::expand(loop->num_iterations()));
            if (!count || *count < 1) {
                legality::unsupported("a replayed loop over " + loop->indvar()->get_name() + " of no constant count");
            }
            legality::TripCount trips;
            trips.offset = *count;
            loop_trips_[loop] = trips;
            check_program_steps(loop->root());
            continue;
        }
        // A sequential loop around the program's steps whose trips can be counted, which the cores replay (see
        // ProgramEmitter); other loops are emitted as loops.
        if (auto* sequential = dynamic_cast<structured_control_flow::For*>(loop); sequential && replayed_loop(*loop)) {
            legality::TripCount trips;
            if (legality::sequential_loop_obstacle(sdfg_, analysis_manager_, *sequential, trips).empty()) {
                loop_trips_[sequential] = trips;
                check_program_steps(sequential->root());
                continue;
            }
        }
        // A loop over tiles, or around datapaths, holds steps; any other loop that computes is a step.
        bool holds_steps = false;
        bool computes = false;
        std::function<void(structured_control_flow::ControlFlowNode&)> visit = [&](auto& node) {
            if (auto inner = dynamic_cast<structured_control_flow::StructuredLoop*>(&node)) {
                holds_steps |= inner->schedule_type().value() == ScheduleType_Axelera::value();
                visit(inner->root());
            } else if (auto block = dynamic_cast<structured_control_flow::Block*>(&node)) {
                for (auto* library : block->dataflow().library_nodes()) {
                    holds_steps |= dynamic_cast<sdfg::tiles::TileCopyNode*>(library) != nullptr;
                }
                computes |= !block->dataflow().tasklets().empty();
            } else if (auto nested = dynamic_cast<structured_control_flow::Sequence*>(&node)) {
                for (size_t k = 0; k < nested->size(); ++k) {
                    visit(nested->at(k));
                }
            }
        };
        visit(loop->root());
        if (holds_steps) {
            check_program_steps(loop->root());
            continue;
        }
        if (!computes || fill_nest(sdfg_, *loop) || !element_copy_nest(sdfg_, *loop, loaded_scalars_).empty()) {
            continue;
        }
        auto reason = legality::datapath_obstacle(sdfg_, analysis_manager_, *analysis::batched_nest(*loop).nest, 1);
        if (reason.empty()) {
            reason = "it was not scheduled for Axelera";
        }
        throw std::runtime_error(
            "AxScript codegen: the loop over " + loop->indvar()->get_name() + " cannot run on Axelera: " + reason
        );
    }
}

void AxScriptCodeGenerator::check_loops(structured_control_flow::Sequence& sequence) {
    auto cores = num_cores(analysis_manager_.options());
    for (size_t i = 0; i < sequence.size(); ++i) {
        if (auto sequential = dynamic_cast<structured_control_flow::For*>(&sequence.at(i))) {
            legality::TripCount trips;
            if (auto reason = legality::sequential_loop_obstacle(sdfg_, analysis_manager_, *sequential, trips);
                !reason.empty()) {
                throw std::runtime_error(
                    "AxScript codegen: the loop over " + sequential->indvar()->get_name() +
                    " cannot run on Axelera: " + reason
                );
            }
            loop_trips_[sequential] = trips;
            check_loops(sequential->root());
            continue;
        }
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&sequence.at(i));
        if (!loop) {
            continue;
        }
        // Whichever schedule a loop took, its addresses are fixed when it is compiled.
        if (auto access = legality::data_selected_access(sdfg_, *loop); !access.empty()) {
            throw std::runtime_error(
                "AxScript codegen: the loop over " + loop->indvar()->get_name() +
                " cannot run on Axelera: it accesses " + access +
                ", an element that data selects, which only the RISC-V reads, and only when the selected "
                "block is neither written in the loop nor selected by values it computes"
            );
        }
        auto& schedule = loop->schedule_type();
        // The steps of the programs the scheduler's realize staged that LoopScheduler could not map onto datapaths.
        if (ScheduleType_Axelera::is(schedule, Level::Core)) {
            check_program_steps(loop->root());
        }
        if (!ScheduleType_Axelera::is(schedule, Level::Core) && !ScheduleType_Axelera::is(schedule, Level::Row) &&
            !ScheduleType_Axelera::is(schedule, Level::Stream) && !fill_nest(sdfg_, *loop) &&
            element_copy_nest(sdfg_, *loop, loaded_scalars_).empty()) {
            // On the cores the scheduler would have taken, so that the reason is what kept it from scheduling.
            auto taken = legality::datapath_cores(sdfg_, analysis_manager_, *loop, cores);
            auto reason = legality::datapath_obstacle(sdfg_, analysis_manager_, *loop, taken);
            if (reason.empty()) {
                reason = "it was not scheduled for Axelera";
            }
            throw std::runtime_error(
                "AxScript codegen: the loop over " + loop->indvar()->get_name() + " cannot run on Axelera: " + reason
            );
        }
    }
}

namespace {

/// The copy @p block consists of, if it is one copy of a fixed span of contiguous elements between two arrays at fixed
/// offsets that start at the same lane of their PWORDs, which a DMA moves between DDR buffers (see emit_ddr_copy).
const math::tensor::TensorCopyNode*
ddr_copy(const StructuredSDFG& sdfg, const AxScriptLanguageExtension& lang, structured_control_flow::Block& block) {
    auto nodes = block.dataflow().library_nodes();
    auto* copy = nodes.size() == 1 ? dynamic_cast<const math::tensor::TensorCopyNode*>(*nodes.begin()) : nullptr;
    // A row spread writes each element into all lanes of its own PWORD (see analysis::row_spread).
    if (!copy || copy->implementation_type() == ImplementationType_AxeleraRowSpread || copy->layout_x().dims() != 1 ||
        copy->layout_y().dims() != 1 ||
        !sdfg::symbolic::eq(copy->layout_x().get_stride(0), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(copy->layout_y().get_stride(0), sdfg::symbolic::one()) ||
        !sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_x().offset())) ||
        !sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_y().offset())) ||
        !sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_x().get_dim(0)))) {
        return nullptr;
    }
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto from = *sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_x().offset()));
    auto to = *sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_y().offset()));
    auto elements = *sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_x().get_dim(0)));
    if (from < 0 || to < 0 || from % lanes != to % lanes) {
        return nullptr;
    }
    // Partial PWORDs are merged element by element: only between buffers of a 32-bit element per lane.
    if (from % lanes != 0 || elements % lanes != 0) {
        for (auto& edge : block.dataflow().in_edges(*copy)) {
            auto& name = static_cast<const data_flow::AccessNode&>(edge.src()).data();
            auto declared = analysis::declaration(sdfg, name);
            if (!declared || types::bit_width(declared->primitive_type()) != 32 || lang.is_row_results(name)) {
                return nullptr;
            }
        }
    }
    return copy;
}

} // namespace

void AxScriptCodeGenerator::collect_steps(
    structured_control_flow::Sequence& sequence, std::vector<structured_control_flow::ControlFlowNode*>& steps
) {
    auto& root = sequence;
    std::unordered_set<size_t> fused;
    // The blocks around reductions belong to their datapaths, also those computing only scalars.
    std::unordered_set<size_t> reduction_blocks;
    for (size_t i = 0; i < root.size(); ++i) {
        if (auto reduce = dynamic_cast<structured_control_flow::Reduce*>(&root.at(i))) {
            try {
                auto kernel = codegen::match_reduction(sdfg_, analysis_manager_, *reduce);
                reduction_blocks.insert(kernel.init);
                for (auto k = kernel.writeback; k < kernel.end; ++k) {
                    reduction_blocks.insert(k);
                }
            } catch (const std::runtime_error&) {
                // Named when the reduction is collected below.
            }
        }
    }
    for (size_t i = 0; i < root.size(); ++i) {
        if (auto block = dynamic_cast<structured_control_flow::Block*>(&root.at(i));
            block && (analysis::transpose_of(*block) || lane_gather(*block) || analysis::row_spread(*block))) {
            steps.push_back(block);
            continue;
        }
        if (auto block = dynamic_cast<structured_control_flow::Block*>(&root.at(i))) {
            if (auto loads = scalar_loads(sdfg_, *block); !loads.empty()) {
                for (auto& load : loads) {
                    loaded_scalars_.insert(load.target);
                }
                steps.push_back(block);
                continue;
            }
            if (auto copy = indexed_copy(sdfg_, *block, selectors())) {
                indexed_sources_.insert(copy->source);
                steps.push_back(block);
                continue;
            }
            if (ddr_copy(sdfg_, language_extension_, *block)) {
                steps.push_back(block);
                continue;
            }
            // A scalar argmax is broadcast like a loaded scalar, so that it can select what later steps read.
            if (auto arg = arg_step(*block)) {
                if (dynamic_cast<const types::Scalar*>(&sdfg_.type(arg->output))) {
                    loaded_scalars_.insert(arg->output);
                }
                steps.push_back(block);
                continue;
            }
            if (!element_copies(sdfg_, *block, loaded_scalars_).empty()) {
                steps.push_back(block);
                continue;
            }
            // Scalars computed from scalars live, like loaded ones, as uniforms.
            if (auto computed = scalar_step(sdfg_, *block); !computed.empty() && !reduction_blocks.contains(i)) {
                loaded_scalars_.insert(computed.begin(), computed.end());
                steps.push_back(block);
                continue;
            }
        }
        if (auto sequential = dynamic_cast<structured_control_flow::For*>(&root.at(i))) {
            counters_.insert(sequential->indvar()->get_name());
            collect_steps(sequential->root(), loop_bodies_[sequential]);
            steps.push_back(sequential);
            continue;
        }
        auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&root.at(i));
        if (!loop) {
            continue;
        }
        auto& schedule = loop->schedule_type();
        if (ScheduleType_Axelera::is(schedule, Level::Core)) {
            num_cores_ = std::max(num_cores_, ScheduleType_Axelera::num_cores(schedule));
        }
        if (auto reduce = dynamic_cast<structured_control_flow::Reduce*>(loop)) {
            auto kernel = codegen::match_reduction(sdfg_, analysis_manager_, *reduce);
            fused.insert(kernel.init);
            for (auto k = kernel.writeback; k < kernel.end; ++k) {
                fused.insert(k);
            }
            if (dynamic_cast<const types::Scalar*>(&sdfg_.type(kernel.output.container))) {
                reduction_results_.insert(kernel.output.container);
            }
        }
        steps.push_back(loop);
    }

    for (size_t i = 0; i < root.size(); ++i) {
        auto& child = root.at(i);
        if (fused.contains(i) || dynamic_cast<structured_control_flow::StructuredLoop*>(&child)) {
            continue;
        }
        if (auto block = dynamic_cast<structured_control_flow::Block*>(&child);
            block &&
            (std::ranges::empty(block->dataflow().nodes()) || manages_transients(sdfg_, *block) ||
             analysis::transpose_of(*block) || lane_gather(*block) || analysis::row_spread(*block) ||
             !scalar_loads(sdfg_, *block).empty() || indexed_copy(sdfg_, *block, selectors()) || arg_step(*block) ||
             ddr_copy(sdfg_, language_extension_, *block) || !element_copies(sdfg_, *block, loaded_scalars_).empty() ||
             (!scalar_step(sdfg_, *block).empty() && !reduction_blocks.contains(i)))) {
            continue;
        }
        if (auto assignments = dynamic_cast<structured_control_flow::AssignmentBlock*>(&child);
            assignments && assignments->assignments().empty()) {
            continue;
        }
        // Outputs leave through A.output, so the function's final void return needs no code.
        if (auto ret = dynamic_cast<structured_control_flow::Return*>(&child);
            ret && ret->data().empty() && i + 1 == root.size() && &root == &sdfg_.root()) {
            continue;
        }
        legality::unsupported("code outside a datapath loop (element " + std::to_string(child.element_id()) + ")");
    }
}

void AxScriptCodeGenerator::collect_buffers() {
    auto& arguments_analysis = analysis_manager_.get<sdfg::analysis::ArgumentsAnalysis>();
    auto& arguments = arguments_analysis.arguments(analysis_manager_, sdfg_.root());
    auto matrices = analysis::matrix_arguments(sdfg_);
    // Tile copies address their operands through bare pointers, which the analysis cannot size.
    bool sized = arguments_analysis.argument_size_known(analysis_manager_, sdfg_.root(), false);

    for (auto& name : sdfg_.arguments()) {
        auto type_declaration = analysis::declaration(sdfg_, name);
        const auto& type = *type_declaration;
        // An integer argument that counts a sequential loop's iterations reaches the AI cores as a uniform float.
        if (std::ranges::any_of(loop_trips_, [&](auto& loop) {
                return !loop.second.loaded && loop.second.parameter == name;
            })) {
            buffers_.push_back({name, 1, false});
            continue;
        }
        auto it = arguments.find(name);
        if (it == arguments.end()) {
            legality::unsupported("unused argument " + name);
        }
        if (auto scalar = dynamic_cast<const types::Scalar*>(&type);
            scalar && scalar->primitive_type() == types::PrimitiveType::Float) {
            if (it->second.is_output) {
                legality::unsupported("writing scalar argument " + name);
            }
            buffers_.push_back({name, 1, false});
            language_extension_.add_uniform(name);
            continue;
        }
        auto pointer = dynamic_cast<const types::Pointer*>(&type);
        auto element = pointer && pointer->has_pointee_type()
                           ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                           : nullptr;
        if (!element) {
            legality::unsupported("argument " + name + " of type " + type.print());
        }
        bool read = it->second.is_explicit_input;
        // A state argument is an input the RISC-V writes into in place.
        bool written = it->second.is_output && !state_updates_.contains(name);
        if (read && written && !initialized_outputs_.contains(name)) {
            legality::unsupported("argument " + name + ", which is both read and written,");
        }
        auto primitive = element->primitive_type();
        // Index arrays reach the device as 32 bits (int64 narrowed, which the host checks); the RISC-V reads and writes
        // them.
        if (primitive == types::PrimitiveType::Int64 || primitive == types::PrimitiveType::Int32) {
            primitive = types::PrimitiveType::Int32;
        } else {
            language_extension_.vector_type(primitive);
        }

        if (auto matrix = matrices.find(name); matrix != matrices.end()) {
            auto count = matrix->second.elements;
            auto known = analysis::argument_elements(sdfg_, name);
            // Copies at offsets data selects reach any row: the whole array, as the frontend's shapes give it.
            if (known && (indexed_sources_.contains(name) || state_updates_.contains(name))) {
                count = std::max(count, *known);
            }
            // An input whose reads end within a row is uploaded in whole rows, which the caller's array holds; so is
            // an output the module starts as a copy of the caller's values, which it returns as they are.
            auto row = matrix->second.row_length;
            if (known && (!written || initialized_outputs_.contains(name)) && row > 0 && count % row != 0 &&
                (count + row - 1) / row * row <= *known) {
                count = (count + row - 1) / row * row;
            }
            buffers_.push_back({name, count, written, matrix->second.row_length, primitive});
            continue;
        }
        sdfg::symbolic::Expression elements = SymEngine::null;
        if (sized) {
            auto& sizes = arguments_analysis.argument_sizes(analysis_manager_, sdfg_.root(), false);
            auto& element_sizes = arguments_analysis.argument_element_sizes(analysis_manager_, sdfg_.root(), false);
            elements = sdfg::symbolic::expand(sdfg::symbolic::div(sizes.at(name), element_sizes.at(name)));
        } else if (auto tile = analysis_manager_.get<sdfg::memory::LayoutAnalysis>().tile(sdfg_.root(), name)) {
            // Copies of other arguments leave the analysis without sizes for all of them; this one datapaths address.
            auto range = tile->contiguous_range();
            if (!range.second.is_null()) {
                elements = sdfg::symbolic::expand(sdfg::symbolic::add(range.second, sdfg::symbolic::one()));
            }
        }
        // Arrays some access reaches only at offsets data selects take their extent from the frontend's sizes: the
        // inputs' element counts, or an output's shape.
        if (elements.is_null() || !SymEngine::is_a<SymEngine::Integer>(*elements)) {
            if (auto known = analysis::argument_elements(sdfg_, name)) {
                elements = sdfg::symbolic::integer(*known);
            }
        }
        if (elements.is_null()) {
            if (auto found = sdfg_.metadata().find(name + "_shape"); found != sdfg_.metadata().end()) {
                auto shape = nlohmann::json::parse(found->second, nullptr, false);
                if (shape.is_array() && std::ranges::all_of(shape, [](auto& extent) {
                        return extent.is_number_integer();
                    })) {
                    int64_t count = 1;
                    for (auto& extent : shape) {
                        count *= extent.template get<int64_t>();
                    }
                    elements = sdfg::symbolic::integer(count);
                }
            }
        }
        if (elements.is_null()) {
            legality::unsupported("argument " + name + " of unknown size");
        }
        if (!SymEngine::is_a<SymEngine::Integer>(*elements)) {
            legality::unsupported("argument " + name + " of dynamic size " + elements->__str__());
        }
        auto count = SymEngine::down_cast<const SymEngine::Integer&>(*elements).as_int();
        // Copies at offsets data selects reach any element: the whole array, as the frontend's sizes give it.
        if (indexed_sources_.contains(name) || state_updates_.contains(name)) {
            if (auto known = analysis::argument_elements(sdfg_, name)) {
                count = std::max(count, *known);
            }
        }
        buffers_.push_back({name, count, written, 0, primitive});
    }

    for (auto& [input, source] : input_sources_) {
        auto original = std::ranges::find_if(buffers_, [&](auto& buffer) {
            return buffer.name == source;
        });
        if (original == buffers_.end()) {
            legality::unsupported("input snapshot " + input + " of " + source + ", which is not an argument,");
        }
        auto copy = *original;
        copy.name = input;
        copy.is_output = false;
        copy.row_length = 0;
        if (auto matrix = matrices.find(input); matrix != matrices.end()) {
            copy.elements = matrix->second.elements;
            copy.row_length = matrix->second.row_length;
        } else if (auto tile = analysis_manager_.get<sdfg::memory::LayoutAnalysis>().tile(sdfg_.root(), input)) {
            auto end = tile->contiguous_range().second;
            if (end.is_null() || !SymEngine::is_a<SymEngine::Integer>(*end)) {
                legality::unsupported("input snapshot " + source + " of unknown or dynamic size");
            }
            copy.elements = SymEngine::down_cast<const SymEngine::Integer&>(*end).as_int() + 1;
        } else if (!initialized_outputs_.contains(source)) {
            legality::unsupported("input snapshot " + source + " of unknown size");
        }
        if (initialized_outputs_.contains(source)) {
            copy.elements = std::max(copy.elements, original->elements);
        }
        buffers_.push_back(copy);
    }

    // Arrays and pointers datapaths and programs hand each other; local buffers of programs are allocated by the
    // program. A pointer takes its extent from the tile copies addressing it as a matrix.
    std::vector<std::string> transients;
    for (auto& name : sdfg_.containers()) {
        transients.push_back(name);
    }
    // Containers come in no particular order, which a JSON round trip changes.
    std::ranges::sort(transients);
    for (auto& name : transients) {
        if (input_sources_.contains(name)) {
            continue;
        }
        auto type_declaration = analysis::declaration(sdfg_, name);
        const auto& type = *type_declaration;
        if (!sdfg_.is_transient(name) || type.storage_type() == StorageType_L1() ||
            type.storage_type() == StorageType_IMC()) {
            continue;
        }
        auto matrix = matrices.find(name);
        int64_t row_length = matrix == matrices.end() ? 0 : matrix->second.row_length;
        const types::Scalar* element = nullptr;
        int64_t count = 0;
        if (auto array = dynamic_cast<const types::Array*>(&type)) {
            element = dynamic_cast<const types::Scalar*>(&array->element_type());
            if (!element || !SymEngine::is_a<SymEngine::Integer>(*array->num_elements())) {
                legality::unsupported("local array " + name + " of type " + type.print());
            }
            count = SymEngine::down_cast<const SymEngine::Integer&>(*array->num_elements()).as_int();
        } else if (auto pointer = dynamic_cast<const types::Pointer*>(&type)) {
            element = pointer->has_pointee_type() ? dynamic_cast<const types::Scalar*>(&pointer->pointee_type())
                                                  : nullptr;
            // Rows stored apart by a pitch (see transformations::ArrayPadding) end in the last row's padding, past
            // what the tile copies address.
            std::optional<int64_t> allocated;
            if (element && (matrix == matrices.end() || transformations::row_length(sdfg_, name))) {
                allocated = analysis::allocated_elements(sdfg_, name, *element);
            }
            if (!element || (matrix == matrices.end() && !allocated)) {
                legality::unsupported(
                    "local pointer " + name + ", whose extent neither a tile copy nor a malloc determines,"
                );
            }
            count = allocated ? *allocated : matrix->second.elements;
        } else {
            continue;
        }
        // Results per row hold a PWORD per element, a vector of them whatever rows they belong to.
        if (row_results_.contains(name)) {
            count *= static_cast<int64_t>(PWORD_LANES);
            row_length = 0;
            language_extension_.add_row_results(name);
        }
        auto primitive = element->primitive_type();
        // Indices the RISC-V computes, as int32 like the index arrays it reads.
        if (primitive == types::PrimitiveType::Int64) {
            primitive = types::PrimitiveType::Int32;
        } else {
            language_extension_.vector_type(primitive);
        }
        buffers_.push_back({name, count, false, row_length, primitive, true, type.storage_type() == StorageType_L2()});
    }
    for (auto& name : loaded_scalars_) {
        buffers_.push_back({name, 1, false, 0, types::PrimitiveType::Float, true});
        language_extension_.add_uniform(name);
    }
    for (auto& name : reduction_results_) {
        buffers_.push_back({name, 1, false, 0, types::PrimitiveType::Float, true});
        language_extension_.add_uniform(name);
    }

    // Reductions per row store each result as a PWORD of its own (their lane reductions broadcast it), also into an
    // argument the program returns them in; the host reads lane 0 of each (see _docc_row_result_outputs). An input
    // they read so, as the old values of an output a reduction adds to, the host spreads (see
    // _docc_row_result_inputs); an output's old values reach the program through an input of their own.
    for (auto& buffer : buffers_) {
        if (buffer.transient || !row_results_.contains(buffer.name)) {
            continue;
        }
        buffer.elements *= static_cast<int64_t>(PWORD_LANES);
        buffer.row_length = 0;
        language_extension_.add_row_results(buffer.name);
    }

    for (auto& buffer : buffers_) {
        language_extension_.set_elements(buffer.name, buffer.elements);
        if (buffer.row_length == 0) {
            continue;
        }
        auto lanes = static_cast<int64_t>(PWORD_LANES);
        for (auto row_length : matrices.at(buffer.name).row_lengths) {
            if (row_length % lanes != 0 || buffer.elements % row_length != 0) {
                legality::
                    unsupported("buffer " + buffer.name + " with rows of " + std::to_string(row_length) + " elements");
            }
            if (row_length != buffer.row_length) {
                buffer.views.push_back(row_length);
            }
        }
        language_extension_.set_matrix(buffer.name, buffer.row_length / lanes);
    }
}

void AxScriptCodeGenerator::tile_constants() {
    std::set<std::string> constants;
    if (auto it = sdfg_.metadata().find(std::string(CONSTANT_ARGUMENTS)); it != sdfg_.metadata().end()) {
        std::stringstream names(it->second);
        for (std::string name; std::getline(names, name, ',');) {
            constants.insert(name);
        }
    }
    // The tile shape, rows and elements per row, each candidate's accesses all read; nullopt once one does not.
    std::map<std::string, std::optional<std::pair<int64_t, int64_t>>> tiles;
    for (size_t i = 0; i < sdfg_.arguments().size(); ++i) {
        auto& name = sdfg_.arguments()[i];
        auto buffer = std::ranges::find_if(buffers_, [&](auto& candidate) {
            return candidate.name == name;
        });
        // An indexed source is read in blocks only, which can take their target's rows (see below).
        if (buffer != buffers_.end() && constants.contains(argument_order_[i]) && !buffer->is_output &&
            !buffer->transient && (buffer->row_length > 0 || indexed_sources_.contains(name)) &&
            buffer->views.empty()) {
            tiles[name] = std::pair<int64_t, int64_t>{0, 0};
        }
    }
    // Copies of blocks at offsets data selects, such as a selected expert's weights, leave a constant's layout in
    // their target: if each block is whole groups of a tile's rows, the target, which only the copy writes, stores
    // its tiles one after the other as well, and the copy moves the block as it is.
    std::vector<IndexedCopy> copies;
    std::set<const data_flow::DataFlowNode*> copy_nodes;
    visitor::for_each_block(sdfg_.root(), [&](structured_control_flow::Block& block) {
        if (auto copy = indexed_copy(sdfg_, block, selectors())) {
            copies.push_back(*copy);
            for (auto* node : block.dataflow().library_nodes()) {
                copy_nodes.insert(node);
            }
        }
    });
    for (auto& copy : copies) {
        auto target = std::ranges::find_if(buffers_, [&](auto& candidate) {
            return candidate.name == copy.target;
        });
        if (copy.store || !tiles.contains(copy.source)) {
            tiles.erase(copy.source);
        } else if (target != buffers_.end() && target->transient && target->row_length > 0 && target->views.empty() &&
                   !target->is_output) {
            tiles.emplace(copy.target, std::pair<int64_t, int64_t>{0, 0});
        }
    }
    for (auto& copy : copies) {
        if (copy.store) {
            tiles.erase(copy.target);
        }
    }
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    // The tile a copy reads, if it reads one at an offset whose terms each step whole tiles down or along the rows.
    auto tile_of = [&](const sdfg::tiles::TileCopyNode& copy,
                       int64_t row_length) -> std::optional<std::pair<int64_t, int64_t>> {
        auto& src = copy.plan().src;
        if (copy.direction() != sdfg::tiles::CopyDirection::In || !copy.guard().trivial() || src.dims() != 2 ||
            !sdfg::symbolic::eq(src.get_stride(0), sdfg::symbolic::integer(row_length)) ||
            !sdfg::symbolic::eq(src.get_stride(1), sdfg::symbolic::one())) {
            return std::nullopt;
        }
        auto rows = sdfg::symbolic::constant(src.get_dim(0)), length = sdfg::symbolic::constant(src.get_dim(1));
        if (!rows || !length || *rows <= 0 || *length <= 0 || *length % lanes != 0 || *length >= row_length ||
            row_length % *length != 0) {
            return std::nullopt;
        }
        auto offset = src.offset();
        for (auto* node = dynamic_cast<const structured_control_flow::ControlFlowNode*>(copy.get_parent().get_parent());
             node;
             node = node->get_parent()) {
            if (auto loop = dynamic_cast<const structured_control_flow::StructuredLoop*>(node)) {
                auto step = sdfg::symbolic::symbol("_docc_tile_step_" + loop->indvar()->get_name());
                offset = sdfg::symbolic::
                    subs(offset, loop->indvar(), sdfg::symbolic::add(loop->init(), sdfg::symbolic::mul(loop->stride(), step)));
            }
        }
        offset = sdfg::symbolic::fold_integer_divisions(sdfg::symbolic::expand(offset));
        if (!sdfg::symbolic::has_integer_coefficients(offset)) {
            return std::nullopt;
        }
        for (auto& term : sdfg::symbolic::summands(offset)) {
            auto factor = sdfg::symbolic::integer_coefficient(term);
            bool literal = SymEngine::is_a<SymEngine::Integer>(*term);
            auto row = factor / row_length, column = factor % row_length;
            if (factor < 0 || (!literal && row != 0 && column != 0) || row % *rows != 0 || column % *length != 0) {
                return std::nullopt;
            }
        }
        return std::pair{*rows, *length};
    };
    visitor::for_each_block(sdfg_.root(), [&](structured_control_flow::Block& block) {
        auto& dataflow = block.dataflow();
        for (auto& node : dataflow.nodes()) {
            auto access = dynamic_cast<const data_flow::AccessNode*>(&node);
            auto found = access ? tiles.find(access->data()) : tiles.end();
            if (found == tiles.end() || !found->second) {
                continue;
            }
            auto& buffer = *std::ranges::find_if(buffers_, [&](auto& candidate) {
                return candidate.name == found->first;
            });
            // Written only by the copies that carry tiles, besides its allocation.
            bool tiled = std::ranges::all_of(dataflow.in_edges(*access), [&](auto& edge) {
                return copy_nodes.contains(&edge.src()) || dynamic_cast<const stdlib::MallocNode*>(&edge.src());
            });
            for (auto& edge : dataflow.out_edges(*access)) {
                // The copy takes its source as X and its target, which it writes, as Y; freeing reads no element.
                if (copy_nodes.contains(&edge.dst()) || dynamic_cast<const stdlib::FreeNode*>(&edge.dst())) {
                    continue;
                }
                auto copy = dynamic_cast<const sdfg::tiles::TileCopyNode*>(&edge.dst());
                auto tile = copy && edge.dst_conn() == "_src" ? tile_of(*copy, buffer.row_length) : std::nullopt;
                tiled &= tile && (found->second->first == 0 || *tile == *found->second) &&
                         (buffer.elements / buffer.row_length) % tile->first == 0;
                if (tiled) {
                    found->second = tile;
                }
            }
            if (!tiled) {
                found->second = std::nullopt;
            }
        }
    });
    // A copy's source and target take the same tiles, of which each block is whole groups of rows.
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& copy : copies) {
            auto source = tiles.find(copy.source), target = tiles.find(copy.target);
            if (source == tiles.end() || target == tiles.end()) {
                continue;
            }
            auto& source_buffer = *std::ranges::find_if(buffers_, [&](auto& candidate) {
                return candidate.name == copy.source;
            });
            auto& target_buffer = *std::ranges::find_if(buffers_, [&](auto& candidate) {
                return candidate.name == copy.target;
            });
            std::optional<std::pair<int64_t, int64_t>> tile;
            if (source->second && target->second &&
                (source->second->first == 0 || target->second->first == 0 || *source->second == *target->second)) {
                tile = source->second->first == 0 ? target->second : source->second;
            }
            if (tile && tile->first != 0) {
                auto group = tile->first * target_buffer.row_length;
                bool whole = (source_buffer.row_length == 0 || source_buffer.row_length == target_buffer.row_length) &&
                             copy.elements % group == 0 && target_buffer.elements % group == 0 &&
                             source_buffer.elements % group == 0;
                for (auto& term : sdfg::symbolic::summands(sdfg::symbolic::expand(copy.offset))) {
                    whole &= sdfg::symbolic::integer_coefficient(term) % group == 0;
                }
                if (!whole) {
                    tile = std::nullopt;
                }
            }
            if (tile != source->second || tile != target->second) {
                source->second = tile;
                target->second = tile;
                changed = true;
            }
        }
    }
    for (auto& copy : copies) {
        auto tile = tiles.find(copy.source);
        if (tile != tiles.end() && tile->second && tile->second->first != 0) {
            auto& source = *std::ranges::find_if(buffers_, [&](auto& candidate) {
                return candidate.name == copy.source;
            });
            source.row_length = std::ranges::find_if(buffers_, [&](auto& candidate) {
                                    return candidate.name == copy.target;
                                })->row_length;
        }
    }
    for (auto& [name, tile] : tiles) {
        if (!tile || tile->first == 0) {
            continue;
        }
        auto& buffer = *std::ranges::find_if(buffers_, [&](auto& candidate) {
            return candidate.name == name;
        });
        buffer.tile_rows = tile->first;
        buffer.tile_length = tile->second;
    }
}

int64_t AxScriptCodeGenerator::Buffer::pwords() const {
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    return (elements + lanes - 1) / lanes;
}

std::string AxScriptCodeGenerator::Buffer::shape() const {
    if (row_length == 0) {
        return "(" + std::to_string(pwords()) + ",)";
    }
    if (tile_rows > 0) {
        return "(" + std::to_string(elements / tile_length) + ", " +
               std::to_string(tile_length / static_cast<int64_t>(PWORD_LANES)) + ")";
    }
    return "(" + std::to_string(elements / row_length) + ", " +
           std::to_string(row_length / static_cast<int64_t>(PWORD_LANES)) + ")";
}

std::string AxScriptCodeGenerator::buffer_type(const Buffer& buffer) const {
    auto lanes = buffer.element == types::PrimitiveType::Int32 ? "int32x" + std::to_string(PWORD_LANES)
                                                               : language_extension_.vector_type(buffer.element);
    return buffer.shape() + ", \"" + lanes + "\", scope=" + (buffer.in_l2 ? "A.L2" : "A.DDR");
}

bool AxScriptCodeGenerator::generate() {
    argument_order_ = sdfg_.arguments();
    builder::StructuredSDFGBuilder builder(sdfg_);
    for (auto& reserved : {"A", "atomic", "np", "self"}) {
        if (sdfg_.exists(reserved)) {
            auto renamed = builder.find_new_name("_docc_" + std::string(reserved));
            builder.rename_container(reserved, renamed);
            // Snapshot bindings name containers too.
            if (auto found = sdfg_.metadata().find(ARGUMENT_SNAPSHOTS); found != sdfg_.metadata().end()) {
                auto saved = nlohmann::json::parse(found->second);
                nlohmann::json sources = nlohmann::json::object();
                for (auto& [snapshot, source] : saved.at("sources").items()) {
                    auto name = source.get<std::string>();
                    sources[snapshot == reserved ? renamed : snapshot] = name == reserved ? renamed : name;
                }
                saved["sources"] = sources;
                for (auto& name : saved.at("initialized")) {
                    if (name == reserved) {
                        name = renamed;
                    }
                }
                sdfg_.add_metadata(ARGUMENT_SNAPSHOTS, saved.dump());
            }
        }
    }
    analysis_manager_.invalidate_all();
    // On the program as written: the input snapshots of read/write arguments would hide what keeps a loop off Axelera.
    check_loops(sdfg_.root());
    find_state_arguments();
    split_readwrite_arguments();
    collect_datapaths();
    collect_buffers();
    tile_constants();

    this->main_stream_.changeIndent(+8);
    std::vector<std::string> outputs;
    for (auto& buffer : buffers_) {
        if (buffer.is_output) {
            outputs.push_back(buffer.name);
        }
        if (buffer.is_output || buffer.transient) {
            this->main_stream_ << buffer.name << " = A.alloc_buffer(" << buffer_type(buffer) << ")" << std::endl;
        }
        // Programs that access it in other rows address views of it, which share its memory.
        for (auto row_length : buffer.views) {
            this->main_stream_ << view_name(buffer.name, row_length) << " = atomic.reshape(" << buffer.name
                               << ", shape=(" << buffer.elements / row_length << ", "
                               << row_length / static_cast<int64_t>(PWORD_LANES) << "))" << std::endl;
            uses_operators_ = true;
        }
    }
    // Selections and trip counts the device computes can fail there, and so can replaying a loop's body; the host
    // checks the others.
    checks_status_ = !loaded_scalars_.empty() || !indexed_sources_.empty() || !loop_trips_.empty();
    if (checks_status_) {
        this->main_stream_ << STATUS << " = A.alloc_buffer((1,), \"float32x64\", scope=A.DDR)" << std::endl;
        outputs.push_back(STATUS);
        this->main_stream_ << "with A.AICore(core=0):" << std::endl;
        this->main_stream_ << "    A.sync(buffers=[" << STATUS << "])" << std::endl;
        this->main_stream_ << "    with A.Invoke(core=None):" << std::endl;
        this->main_stream_ << "        A.extern(\"_docc_status_reset\", " << STATUS << ")" << std::endl;
        this->main_stream_ << "    A.sync(buffers=[" << STATUS << "])" << std::endl;
        sync_after(this->main_stream_, 1);
    }

    for (auto& [name, updates] : state_updates_) {
        if (device_state_.contains(name)) {
            // Its stores stay on the device: nothing returns.
            continue;
        }
        auto state = std::ranges::find_if(buffers_, [&](const auto& buffer) {
            return buffer.name == name;
        });
        int64_t elements = 0;
        for (auto& update : updates) {
            elements += update.elements;
        }
        this->main_stream_ << state_rows(name) << " = A.alloc_buffer((" << elements / static_cast<int64_t>(PWORD_LANES)
                           << ",), \"" << language_extension_.vector_type(state->element) << "\", scope=A.DDR)"
                           << std::endl;
        outputs.push_back(state_rows(name));
    }
    if (outputs.empty()) {
        legality::unsupported("a kernel without outputs");
    }

    for (auto& [input, source] : input_sources_) {
        if (!initialized_outputs_.contains(source)) {
            continue;
        }
        auto output = std::ranges::find_if(buffers_, [&](const auto& buffer) {
            return buffer.name == source;
        });
        auto snapshot = std::ranges::find_if(buffers_, [&](const auto& buffer) {
            return buffer.name == input;
        });
        auto flat = [](const Buffer& buffer) {
            return buffer.row_length == 0
                       ? buffer.name
                       : "atomic.reshape(" + buffer.name + ", shape=(" + std::to_string(buffer.pwords()) + ",))";
        };
        this->main_stream_ << "atomic.copy(" << flat(*snapshot) << "[0:" << output->pwords()
                           << "], scope=A.DDR, output=" << flat(*output);
        end_copy(this->main_stream_, language_extension_, true);
        uses_operators_ = true;
        auto bytes = output->pwords() * static_cast<int64_t>(PWORD_LANES) * (types::bit_width(output->element) / 8);
        dma_.streamed_in += bytes;
        dma_.streamed_out += bytes;
    }
    if (!initialized_outputs_.empty()) {
        sync_after(this->main_stream_, 0);
    }

    // Datapaths register the constants they read, which must be allocated before them.
    sdfg::codegen::PrettyPrinter datapaths(this->main_stream_.indent());
    std::optional<LocalBuffers> locals;
    for (auto* step : datapaths_) {
        emit_step(datapaths, step, locals);
    }
    auto lanes = "\"" + language_extension_.vector_type(types::PrimitiveType::Float) + "\"";
    for (size_t k = 0; k < language_extension_.constants().size(); ++k) {
        auto name = AxScriptLanguageExtension::constant_name(k);
        this->main_stream_ << name << " = A.alloc_constant(" << name << "_lanes, " << lanes << ", scope=A.DDR)"
                           << std::endl;
    }
    auto program = datapaths.str();
    if (uses_loops_) {
        std::vector<std::string> fenced;
        for (auto& buffer : buffers_) {
            fenced.push_back(buffer.name);
        }
        // Constants are only read: a load alto moves across a marker still precedes their use. Fencing them would cost
        // alto's memory analysis a visit per constant at every marker.
        if (checks_status_) {
            fenced.push_back(STATUS);
        }
        auto fence = "A.sync(buffers=[" + join(fenced) + "])";
        for (size_t at; (at = program.find(LOOP_FENCE)) != std::string::npos;) {
            program.replace(at, std::string(LOOP_FENCE).size(), fence);
        }
    }
    auto indent = this->main_stream_.indent();
    this->main_stream_.setIndent(0);
    this->main_stream_ << program;
    this->main_stream_.setIndent(indent);

    this->main_stream_ << "A.output(" << join(outputs) << ")" << std::endl;
    this->main_stream_.changeIndent(-8);
    return true;
}


bool AxScriptCodeGenerator::emit_ddr_copy(sdfg::codegen::PrettyPrinter& datapaths, structured_control_flow::Block& block) {
    auto* copy = ddr_copy(sdfg_, language_extension_, block);
    if (!copy) {
        return false;
    }
    auto from = sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_x().offset()));
    auto to = sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_y().offset()));
    auto elements = sdfg::symbolic::constant(sdfg::symbolic::expand(copy->layout_x().get_dim(0)));
    std::string source, target;
    for (auto& edge : block.dataflow().in_edges(*copy)) {
        auto& name = static_cast<const data_flow::AccessNode&>(edge.src()).data();
        (edge.dst_conn() == "X" ? source : target) = name;
    }
    auto buffer_of = [&](const std::string& name) {
        return std::ranges::find_if(buffers_, [&](auto& buffer) {
            return buffer.name == name;
        });
    };
    auto source_buffer = buffer_of(source);
    auto target_buffer = buffer_of(target);
    if (source_buffer == buffers_.end() || target_buffer == buffers_.end()) {
        return false;
    }
    // The DMA moves the whole PWORDs between buffers in DDR as they are, bit for bit; the partial ones at either end
    // of the span, the elements around which stay, core 0 merges into the target's PWORD in L1.
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto head = std::min(*elements, (lanes - *from % lanes) % lanes);
    auto pwords = (*elements - head) / lanes;
    auto tail = *elements - head - pwords * lanes;
    auto whole_from = *from + head;
    auto whole_to = *to + head;
    auto flat = [&](const Buffer& buffer) {
        return buffer.row_length == 0
                   ? buffer.name
                   : "atomic.reshape(" + buffer.name + ", shape=(" + std::to_string(buffer.pwords()) + ",))";
    };
    datapaths << "# docc: " << target << "[" << *to << " : +" << *elements << "] = " << source << "[" << *from << " : +"
              << *elements << "], a DMA between DDR buffers that the cores issue part by part" << std::endl;
    // The cores issue it, so that a replayed loop around it runs it in every iteration, and meet after it, as after a
    // program.
    auto cores = std::max<int64_t>(num_cores_, 1);
    auto share = (pwords + cores - 1) / cores;
    for (int64_t core = 0; core < cores; ++core) {
        auto first = core * share;
        auto end = std::min(pwords, first + share);
        if (first >= end) {
            continue;
        }
        datapaths << "with A.AICore(core=" << core << "):" << std::endl;
        datapaths.changeIndent(+4);
        datapaths << "atomic.copy(" << flat(*source_buffer) << "[" << whole_from / lanes + first << ":"
                  << whole_from / lanes + end << "], scope=A.DDR, output=" << flat(*target_buffer) << "["
                  << whole_to / lanes + first << ":" << whole_to / lanes + end << "]";
        end_copy(datapaths, language_extension_, true);
        datapaths.changeIndent(-4);
    }
    auto merge = [&](int64_t at_from, int64_t at_to, int64_t count) {
        if (count <= 0) {
            return;
        }
        auto id = std::to_string(language_extension_.next_datapath());
        auto source_pword = "_docc_merge_source" + id;
        auto target_pword = "_docc_merge_target" + id;
        datapaths << "with A.AICore(core=0):" << std::endl;
        datapaths.changeIndent(+4);
        for (auto& pword : {source_pword, target_pword}) {
            datapaths << pword << " = A.alloc_buffer((1,), \"float32x64\", scope=A.L1)" << std::endl;
            datapaths << pword << "_s = A.alloc_buffer((" << lanes << ",), \"float32\", scope=A.L1, data=" << pword
                      << ".data)" << std::endl;
        }
        datapaths << "atomic.copy(" << flat(*source_buffer) << "[" << at_from / lanes << ":" << at_from / lanes + 1
                  << "], scope=A.L1, output=" << source_pword;
        end_copy(datapaths, language_extension_, true);
        datapaths << "atomic.copy(" << flat(*target_buffer) << "[" << at_to / lanes << ":" << at_to / lanes + 1
                  << "], scope=A.L1, output=" << target_pword;
        end_copy(datapaths, language_extension_, true);
        auto fence = "A.sync(buffers=[" + source_pword + ", " + source_pword + "_s, " + target_pword + ", " +
                     target_pword + "_s])";
        datapaths << fence << std::endl;
        datapaths << "with A.Invoke(core=None):" << std::endl;
        datapaths << "    A.extern(\"" << COPY_ROWS << "\", " << source_pword << "_s, " << target_pword << "_s, 1, "
                  << count << ", " << at_from % lanes << ", " << lanes << ", " << at_to % lanes << ", " << lanes << ")"
                  << std::endl;
        datapaths << fence << std::endl;
        datapaths << "atomic.copy(" << target_pword << ", scope=A.DDR, output=" << flat(*target_buffer) << "["
                  << at_to / lanes << ":" << at_to / lanes + 1 << "]";
        end_copy(datapaths, language_extension_, true);
        datapaths.changeIndent(-4);
        language_extension_.use_copy_rows();
    };
    merge(*from, *to, head);
    merge(whole_from + pwords * lanes, whole_to + pwords * lanes, tail);
    std::vector<std::string> all;
    for (int64_t core = 0; core < cores; ++core) {
        all.push_back(std::to_string(core));
    }
    for (int64_t core = 0; core < cores && cores > 1; ++core) {
        datapaths << "with A.AICore(core=" << core << "):" << std::endl;
        datapaths << "    A.barrier(" << join(all) << ")" << std::endl;
    }
    uses_operators_ = true;
    auto bytes = *elements * (types::bit_width(source_buffer->element) / 8);
    dma_.streamed_in += bytes;
    dma_.streamed_out += bytes;
    return true;
}

void AxScriptCodeGenerator::emit_step(
    sdfg::codegen::PrettyPrinter& datapaths,
    structured_control_flow::ControlFlowNode* step,
    std::optional<LocalBuffers>& locals
) {
    if (auto sequential = dynamic_cast<structured_control_flow::For*>(step)) {
        auto loop = loops_++;
        auto& trips = loop_trips_.at(sequential);
        if (trips.loaded && !emitted_loads_.contains(trips.parameter)) {
            legality::unsupported("a loop counting " + trips.parameter + ", which the program does not load before it,");
        }
        datapaths
            << "# docc: sequential loop over " << sequential->indvar()->get_name() << ", "
            << (trips.parameter.empty() ? std::to_string(trips.offset)
                : trips.divisor > 1
                    ? "(" + std::to_string(trips.offset) + " + " + std::to_string(trips.scale) + " * " +
                          trips.parameter + ") / " + std::to_string(trips.divisor)
                    : std::to_string(trips.offset) + " + " + std::to_string(trips.scale) + " * " + trips.parameter)
            << " iterations of one body the AI cores replay" << std::endl;
        emit_loop_marker(datapaths, loop, 0, trips);
        auto before = dma_;
        dma_ = {};
        active_counters_[sequential->indvar()->get_name()] = {loop, sequential->init(), sequential->stride()};
        for (auto* inner : loop_bodies_.at(sequential)) {
            emit_step(datapaths, inner, locals);
        }
        active_counters_.erase(sequential->indvar()->get_name());
        auto body = dma_;
        dma_ = before;
        // Without a fixed trip count, the counters report one iteration.
        for (int64_t trip = 0; trip < (trips.parameter.empty() ? trips.offset : 1); ++trip) {
            dma_ += body;
        }
        emit_loop_marker(datapaths, loop, 1, trips);
        uses_loops_ = true;
        return;
    }
    if (auto block = dynamic_cast<structured_control_flow::Block*>(step);
        block && !scalar_loads(sdfg_, *block).empty()) {
        emit_scalar_load(datapaths, *block);
        return;
    }
    if (auto block = dynamic_cast<structured_control_flow::Block*>(step); block && emit_ddr_copy(datapaths, *block)) {
        return;
    }
    if (auto block = dynamic_cast<structured_control_flow::Block*>(step)) {
        if (auto copy = indexed_copy(sdfg_, *block, selectors())) {
            if (copy->store) {
                // The selected array is the target: it takes emit_selected_call's source place, whose extent bounds
                // the offset, and the block the other.
                datapaths << "# docc: " << copy->target << "[" << copy->offset->__str__() << " : +" << copy->elements
                          << "] = " << copy->source << "[" << copy->block_offset << " : +" << copy->elements
                          << "], on the RISC-V" << std::endl;
                // A block of row results holds each element in a PWORD of its own (see analysis::row_results).
                auto block_offset = copy->block_offset;
                if (row_results_.contains(copy->source)) {
                    if (copy->elements != 1) {
                        legality::unsupported("a store of several row results of " + copy->source);
                    }
                    block_offset *= static_cast<int64_t>(PWORD_LANES);
                }
                emit_selected_call(
                    datapaths,
                    "_docc_indexed_store",
                    copy->target,
                    copy->source,
                    copy->offset,
                    std::to_string(copy->elements) + ", " + std::to_string(block_offset)
                );
                uses_indexed_stores_ = true;
                if (auto state = state_updates_.find(copy->target);
                    state != state_updates_.end() && !device_state_.contains(copy->target)) {
                    auto update = std::ranges::find_if(state->second, [&](auto& candidate) {
                        return candidate.block == block;
                    });
                    auto source = std::ranges::find_if(buffers_, [&](auto& buffer) {
                        return buffer.name == copy->source;
                    });
                    if (update == state->second.end() || source == buffers_.end()) {
                        legality::
                            unsupported("a store into the state argument " + copy->target + " the host cannot follow");
                    }
                    auto lanes = static_cast<int64_t>(PWORD_LANES);
                    auto flat = source->row_length == 0 ? source->name
                                                        : "atomic.reshape(" + source->name + ", shape=(" +
                                                              std::to_string(source->pwords()) + ",))";
                    datapaths << "# docc: the block also returns to the host, which updates its copy of "
                              << copy->target << std::endl;
                    datapaths << "atomic.copy(" << flat << "[" << update->block_offset / lanes << ":"
                              << (update->block_offset + update->elements) / lanes
                              << "], scope=A.DDR, output=" << state_rows(copy->target) << "[" << update->row / lanes
                              << ":" << (update->row + update->elements) / lanes << "]";
                    end_copy(datapaths, language_extension_, true);
                    uses_operators_ = true;
                    auto bytes = update->elements * (types::bit_width(source->element) / 8);
                    dma_.streamed_in += bytes;
                    dma_.streamed_out += bytes;
                }
            } else if (auto target = std::ranges::find_if(
                           buffers_,
                           [&](auto& buffer) {
                               return buffer.name == copy->target;
                           }
                       );
                       target != buffers_.end() && target->transient && target->tile_rows > 0 &&
                       !selected_offset(copy->source, copy->offset).scalar.empty() &&
                       selected_offset(copy->source, copy->offset).loop_scale == 0) {
                // Each core copies its tiles from the block itself, when it reads them (see DirectGather); the
                // trip of a replayed loop only core 0's RISC-V knows.
                auto selected = selected_offset(copy->source, copy->offset);
                direct_gathers_[copy->target] = {
                    copy->source, selected.scalar, selected.constant, selected.scale, selected.limit
                };
                datapaths << "# docc: the cores copy their tiles of " << copy->target << " = " << copy->source << "["
                          << copy->offset->__str__() << " : +" << copy->elements << "] from it, on their RISC-V"
                          << std::endl;
                uses_indexed_copies_ = true;
                return;
            } else {
                datapaths << "# docc: " << copy->target << " = " << copy->source << "[" << copy->offset->__str__()
                          << " : +" << copy->elements << "], on the RISC-V" << std::endl;
                emit_selected_call(
                    datapaths,
                    "_docc_indexed_copy",
                    copy->source,
                    copy->target,
                    copy->offset,
                    std::to_string(copy->elements)
                );
            }
            // The RISC-V moves the block through its data cache: from DDR, or to it.
            auto in_ddr = [&](const std::string& name) {
                auto storage = sdfg_.type(name).storage_type();
                return storage != StorageType_L1() && storage != StorageType_L2() && storage != StorageType_IMC();
            };
            auto bytes =
                copy->elements *
                static_cast<int64_t>(types::bit_width(analysis::declaration(sdfg_, copy->source)->primitive_type()) / 8);
            instrumentation::DmaTraffic traffic;
            traffic.riscv_in = in_ddr(copy->source) ? bytes : 0;
            traffic.riscv_out = in_ddr(copy->target) ? bytes : 0;
            if (traffic.total() != 0) {
                datapaths << "# docc: DMA " << traffic.describe() << std::endl;
            }
            dma_ += traffic;
            sync_after(datapaths, 1);
            uses_indexed_copies_ = true;
            return;
        }
        if (auto arg = arg_step(*block)) {
            emit_arg(datapaths, *arg);
            return;
        }
        if (auto copies = element_copies(sdfg_, *block, loaded_scalars_); !copies.empty()) {
            emit_element_copies(datapaths, copies);
            return;
        }
        if (auto spread = analysis::row_spread(*block)) {
            auto source = language_extension_.buffer_name(spread->source);
            auto target = language_extension_.buffer_name(spread->target);
            datapaths << "# docc: " << spread->count << " elements of " << spread->source << " from " << spread->first
                      << " spread into a PWORD each of " << spread->target << ", on the RISC-V" << std::endl;
            datapaths << "with A.AICore(core=0):" << std::endl;
            datapaths << "    A.sync(buffers=[" << source << ", " << target << "])" << std::endl;
            datapaths << "    with A.Invoke(core=None):" << std::endl;
            // A source of results per row holds each element in a PWORD of its own already.
            auto step = language_extension_.is_row_results(spread->source) ? static_cast<int64_t>(PWORD_LANES) : 1;
            datapaths << "        A.extern(\"_docc_row_spread\", " << source << ", " << target << ", " << spread->first
                      << ", " << spread->count << ", " << step << ")" << std::endl;
            datapaths << "    A.sync(buffers=[" << source << ", " << target << "])" << std::endl;
            sync_after(datapaths, 1);
            uses_row_spreads_ = true;
            return;
        }
        if (auto computed = scalar_step(sdfg_, *block); !computed.empty()) {
            for (auto& scalar : computed) {
                emit_scalar_datapath(language_extension_, datapaths, sdfg_, *block, scalar);
                emitted_loads_.insert(scalar);
            }
            sync_after(datapaths, 1);
            return;
        }
    }
    if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(step)) {
        auto& schedule = loop->schedule_type();
        auto fill = !ScheduleType_Axelera::is(schedule, Level::Core) &&
                            !ScheduleType_Axelera::is(schedule, Level::Row) &&
                            !ScheduleType_Axelera::is(schedule, Level::Stream)
                        ? fill_nest(sdfg_, *loop)
                        : std::nullopt;
        if (fill) {
            emit_fill(datapaths, *fill);
            return;
        }
        if (auto copies = element_copy_nest(sdfg_, *loop, loaded_scalars_); !copies.empty()) {
            emit_element_copies(datapaths, copies);
            return;
        }
    }
    instrumentation::DmaTraffic traffic;
    auto in_l2 = [&](const std::string& name) {
        return sdfg_.type(name).storage_type() == StorageType_L2();
    };
    auto gather = dynamic_cast<structured_control_flow::Block*>(step)
                      ? lane_gather(static_cast<structured_control_flow::Block&>(*step))
                      : nullptr;
    if (gather) {
        // The source's rows and the selection, as one-hot int8 weights over the bytes of four-byte floats, in;
        // the target's rows out.
        auto& block = static_cast<structured_control_flow::Block&>(*step);
        auto source = analysis::operand(block, *gather, "X");
        auto target = analysis::operand(block, *gather, "Y");
        auto element = static_cast<int64_t>(sizeof(float));
        // On the RISC-V, the lanes it picks in and the rows out, through its data cache.
        bool riscv = gather_on_riscv(*gather);
        (in_l2(source) ? traffic.l2_to_l1 : traffic.streamed_in) =
            gather->rows() * (riscv ? gather->target_row() : gather->source_row()) * element;
        (in_l2(target) ? traffic.l1_to_l2 : traffic.streamed_out) = gather->rows() * gather->target_row() * element;
        traffic.ddr_to_imc = riscv ? 0 : gather->source_row() * gather->target_row() * element * element;
    } else if (auto block = dynamic_cast<structured_control_flow::Block*>(step)) {
        auto transpose = *analysis::transpose_of(*block);
        auto bytes =
            transpose.rows * transpose.columns * transpose.matrices *
            static_cast<int64_t>(types::bit_width(analysis::declaration(sdfg_, transpose.source)->primitive_type()) / 8);
        (in_l2(transpose.source) ? traffic.l2_to_l1 : traffic.streamed_in) = bytes;
        (in_l2(transpose.target) ? traffic.l1_to_l2 : traffic.streamed_out) = bytes;
    } else {
        auto loop = static_cast<structured_control_flow::StructuredLoop*>(step);
        traffic = instrumentation::dma_traffic(sdfg_, *loop, row_results_, register_values_);
        // A reduction at the top level stores its result after the loop, one PWORD.
        if (auto reduce = dynamic_cast<structured_control_flow::Reduce*>(loop)) {
            auto output = codegen::match_reduction(sdfg_, analysis_manager_, *reduce).output.container;
            auto bytes =
                static_cast<int64_t>(PWORD_LANES) *
                static_cast<int64_t>(types::bit_width(analysis::declaration(sdfg_, output)->primitive_type()) / 8);
            (sdfg_.type(output).storage_type() == StorageType_L2() ? traffic.l1_to_l2 : traffic.streamed_out) += bytes;
        }
    }
    if (traffic.total() != 0 || traffic.l2_to_l1 != 0 || traffic.l1_to_l2 != 0) {
        datapaths << "# docc: DMA " << traffic.describe() << std::endl;
    }
    dma_ += traffic;

    if (gather) {
        emit_gather(datapaths, static_cast<structured_control_flow::Block&>(*step));
        uses_operators_ = true;
        return;
    }
    if (auto block = dynamic_cast<structured_control_flow::Block*>(step)) {
        emit_transpose(datapaths, *block);
        uses_operators_ = true;
        return;
    }
    auto datapath = static_cast<structured_control_flow::StructuredLoop*>(step);
    if (analysis::is_program(*datapath)) {
        auto cores = dynamic_cast<structured_control_flow::Map*>(datapath);
        if (!cores) {
            legality::unsupported("explicit memory management outside an AI-core loop");
        }
        std::map<std::string, BufferShape> shapes;
        for (auto& buffer : buffers_) {
            if (buffer.row_length != 0) {
                shapes[buffer.name] = {
                    buffer.element,
                    buffer.elements / buffer.row_length,
                    buffer.row_length,
                    {},
                    buffer.views,
                    buffer.tile_rows,
                    buffer.tile_length
                };
            }
        }
        if (!locals) {
            locals = local_buffers(sdfg_);
        }
        ProgramEmitter emitter(sdfg_, language_extension_, datapaths, std::move(shapes), *locals, &analysis_manager_);
        emitter.set_direct_gathers(&direct_gathers_);
        // The cores' regions emit the loops around the program's steps in the same order: each emission of a loop keeps
        // its number over the cores.
        emitter.set_loop_marker(
            [&](const structured_control_flow::For& loop) {
                return loop_trips_.count(&loop) > 0;
            },
            [&](sdfg::codegen::PrettyPrinter& out,
                const structured_control_flow::StructuredLoop& loop,
                int64_t kind,
                int64_t core) {
                auto& emissions = loop_emissions_[{&loop, core}];
                auto emission = kind == 0 ? emissions++ : emissions - 1;
                auto [number, inserted] = loop_numbers_.try_emplace({&loop, emission}, loops_);
                if (inserted) {
                    ++loops_;
                }
                if (number->second >= MAX_LOOPS) {
                    legality::unsupported("more than " + std::to_string(MAX_LOOPS) + " replayed loops in a module");
                }
                emit_core_loop_marker(out, number->second, kind, loop_trips_.at(&loop), core);
                uses_loops_ = true;
                return number->second;
            }
        );
        emitter.emit_cores(*cores);
        uses_operators_ = true;
        sync_after(datapaths, ScheduleType_Axelera::num_cores(cores->schedule_type()));
        return;
    }
    auto dispatcher = sdfg::codegen::create_dispatcher(
        language_extension_, sdfg_, analysis_manager_, *datapath, instrumentation_plan_, arg_capture_plan_
    );
    dispatcher->dispatch(datapaths, this->globals_stream_, *this->library_snippet_factory_);
    auto& schedule = datapath->schedule_type();
    sync_after(datapaths, ScheduleType_Axelera::is(schedule, Level::Core) ? ScheduleType_Axelera::num_cores(schedule) : 0);
}

void AxScriptCodeGenerator::emit_loop_marker(
    sdfg::codegen::PrettyPrinter& out, int64_t loop, int64_t kind, const legality::TripCount& trips
) const {
    for (int64_t core = 0; core < num_cores_; ++core) {
        out << "with A.AICore(core=" << core << "):" << std::endl;
        out.changeIndent(+4);
        emit_core_loop_marker(out, loop, kind, trips, core);
        out.changeIndent(-4);
    }
}

void AxScriptCodeGenerator::emit_core_loop_marker(
    sdfg::codegen::PrettyPrinter& out, int64_t loop, int64_t kind, const legality::TripCount& trips, int64_t core
) const {
    // alto schedules a call without operands, and copies between DDR buffers, by its own dependences; a sync on the
    // module's buffers keeps all its DMAs on the side of the marker the program puts them. The begin marker reads
    // the trip count from a copy of its argument in L1; the end marker, inside the body, takes an unused buffer.
    auto count = "_docc_count_l" + std::to_string(loop) + "_k" + std::to_string(kind) + "_c" + std::to_string(core);
    out << LOOP_FENCE << std::endl;
    if (kind == 0 && !trips.parameter.empty()) {
        out << count << " = atomic.copy(" << trips.parameter << ", scope=A.L1)" << std::endl;
    } else {
        out << count << " = A.alloc_buffer((1,), \"float32x64\", scope=A.L1)" << std::endl;
    }
    out << "with A.Invoke(core=None):" << std::endl;
    out << "    A.extern(\"" << loop_function(core) << "\", " << LOOP_MAGIC << ", " << loop << ", " << kind << ", "
        << trips.offset << ", " << (trips.parameter.empty() ? 0 : trips.scale) << ", "
        << (trips.parameter.empty() ? 1 : trips.divisor) << ", " << trips.cap << ", "
        << (trips.outer.empty() ? 0 : active_counters_.at(trips.outer).loop) << ", " << count << ", "
        << (checks_status_ ? STATUS : count) << ")" << std::endl;
    out << LOOP_FENCE << std::endl;
}

void AxScriptCodeGenerator::emit_scalar_load(sdfg::codegen::PrettyPrinter& out, structured_control_flow::Block& block) {
    for (auto& load : scalar_loads(sdfg_, block)) {
        out << "# docc: " << load.target << " = " << load.source << "[" << load.offset->__str__() << "], on the RISC-V"
            << std::endl;
        emit_selected_call(out, "_docc_load_scalar", load.source, load.target, load.offset, "");
        emitted_loads_.insert(load.target);
    }
    sync_after(out, 1);
    uses_scalar_loads_ = true;
}

void AxScriptCodeGenerator::emit_element_copies(sdfg::codegen::PrettyPrinter& out, const std::vector<ElementCopy>& copies) {
    for (auto& copy : copies) {
        if (loaded_scalars_.contains(copy.source) && !emitted_loads_.contains(copy.source)) {
            legality::unsupported("copying " + copy.source + " before it is computed");
        }
        auto source = language_extension_.buffer_name(copy.source);
        auto target = language_extension_.buffer_name(copy.target);
        out << "# docc: " << copy.count << " elements of " << copy.target << " from " << copy.to << " (step "
            << copy.to_step << ") = " << copy.source << " from " << copy.from << " (step " << copy.from_step
            << "), on the RISC-V" << std::endl;
        out << "with A.AICore(core=0):" << std::endl;
        out << "    A.sync(buffers=[" << source << ", " << target << "])" << std::endl;
        out << "    with A.Invoke(core=None):" << std::endl;
        out << "        A.extern(\"_docc_copy_elements\", " << source << ", " << target << ", " << copy.count << ", "
            << copy.from << ", " << copy.from_step << ", " << copy.to << ", " << copy.to_step << ")" << std::endl;
        out << "    A.sync(buffers=[" << source << ", " << target << "])" << std::endl;
    }
    sync_after(out, 1);
    uses_element_copies_ = true;
}

void AxScriptCodeGenerator::emit_arg(sdfg::codegen::PrettyPrinter& out, const ArgStep& arg) {
    auto layout = [&](const std::string& name, const std::vector<int64_t>& shape) {
        // Element strides of the buffer, whose rows datapaths may have padded to whole PWORDs.
        std::vector<int64_t> strides(shape.size(), 1);
        if (shape.size() == 2) {
            auto buffer = std::ranges::find_if(buffers_, [&](auto& candidate) {
                return candidate.name == name;
            });
            strides[0] = buffer != buffers_.end() && buffer->row_length > 0 ? buffer->row_length : shape[1];
        }
        return strides;
    };
    auto rank = static_cast<int64_t>(arg.shape.size());
    auto x = layout(arg.input, arg.shape);
    auto n = arg.shape.at(arg.axis);
    auto problems = rank == 1 ? 1 : arg.shape.at(1 - arg.axis);
    auto x_problem = rank == 1 ? 0 : x.at(1 - arg.axis);
    auto x_step = x.at(arg.axis);
    int64_t y_problem = 0, y_step = 0;
    bool uniform = dynamic_cast<const types::Scalar*>(&sdfg_.type(arg.output)) != nullptr;
    if (arg.sort) {
        auto y = layout(arg.output, arg.shape);
        y_problem = rank == 1 ? 0 : y.at(1 - arg.axis);
        y_step = y.at(arg.axis);
    } else if (rank == 2) {
        // argmax of each row or column: one index per problem, consecutive.
        y_problem = 1;
    }
    auto input = language_extension_.buffer_name(arg.input);
    auto output = language_extension_.buffer_name(arg.output);
    out << "# docc: " << arg.output << " = " << (arg.sort ? "argsort" : "argmax") << "(" << arg.input << ", axis "
        << arg.axis << "), on the RISC-V" << std::endl;
    out << "with A.AICore(core=0):" << std::endl;
    out << "    A.sync(buffers=[" << input << ", " << output << "])" << std::endl;
    out << "    with A.Invoke(core=None):" << std::endl;
    out << "        A.extern(\"_docc_arg\", " << input << ", " << output << ", " << (arg.sort ? 1 : 0) << ", "
        << problems << ", " << n << ", " << x_problem << ", " << x_step << ", " << y_problem << ", " << y_step << ", "
        << (uniform ? 1 : 0) << ")" << std::endl;
    out << "    A.sync(buffers=[" << input << ", " << output << "])" << std::endl;
    sync_after(out, 1);
    if (uniform) {
        emitted_loads_.insert(arg.output);
    }
    uses_args_ = true;
}

void AxScriptCodeGenerator::emit_fill(sdfg::codegen::PrettyPrinter& out, const Fill& fill) {
    auto buffer = std::ranges::find_if(buffers_, [&](auto& candidate) {
        return candidate.name == fill.target;
    });
    auto end = fill.offset + (fill.rows - 1) * fill.row_stride + fill.count;
    if (buffer == buffers_.end() || end > buffer->elements) {
        legality::unsupported("a fill of " + fill.target + " beyond its buffer");
    }
    std::string value;
    if (fill.constant) {
        value = language_extension_.constant_buffer(*fill.constant);
    } else if (language_extension_.is_uniform(fill.scalar)) {
        value = language_extension_.buffer_name(fill.scalar);
    } else {
        legality::unsupported("a fill with " + fill.scalar + ", which no uniform buffer holds,");
    }
    auto target = language_extension_.buffer_name(fill.target);
    out << "# docc: " << fill.rows << " x " << fill.count << " elements of " << fill.target << " from " << fill.offset
        << " (rows " << fill.row_stride
        << " apart) = " << (fill.constant ? std::to_string(*fill.constant) : fill.scalar) << ", on the RISC-V"
        << std::endl;
    out << "with A.AICore(core=0):" << std::endl;
    out << "    A.sync(buffers=[" << target << ", " << value << "])" << std::endl;
    out << "    with A.Invoke(core=None):" << std::endl;
    out << "        A.extern(\"_docc_fill\", " << target << ", " << value << ", " << fill.offset << ", " << fill.rows
        << ", " << fill.row_stride << ", " << fill.count << ")" << std::endl;
    out << "    A.sync(buffers=[" << target << ", " << value << "])" << std::endl;
    sync_after(out, 1);
    uses_fills_ = true;
}

std::set<std::string> AxScriptCodeGenerator::selectors() const {
    auto all = loaded_scalars_;
    all.insert(counters_.begin(), counters_.end());
    return all;
}

AxScriptCodeGenerator::SelectedOffset AxScriptCodeGenerator::
    selected_offset(const std::string& source, const sdfg::symbolic::Expression& offset) const {
    // offset = constant + scale * scalar + loop_scale * trip, the counter being init + stride * trip.
    auto expr = sdfg::symbolic::expand(offset);
    std::string scalar;
    std::optional<Counter> counter;
    auto trip = sdfg::symbolic::symbol("_docc_trip");
    for (auto& symbol : SymEngine::free_symbols(*expr)) {
        auto name = SymEngine::rcp_static_cast<const SymEngine::Symbol>(symbol)->get_name();
        if (loaded_scalars_.contains(name) && scalar.empty()) {
            scalar = name;
        } else if (auto found = active_counters_.find(name); found != active_counters_.end() && !counter) {
            counter = found->second;
            expr = sdfg::symbolic::expand(
                sdfg::symbolic::subs(
                    expr,
                    sdfg::symbolic::symbol(name),
                    sdfg::symbolic::add(found->second.init, sdfg::symbolic::mul(found->second.stride, trip))
                )
            );
        } else {
            legality::unsupported(
                "reading " + source + " at " + offset->__str__() +
                ", which is not selected by one loaded scalar and one counter of a sequential loop,"
            );
        }
    }
    sdfg::symbolic::ExpressionMapping zero{{trip, sdfg::symbolic::zero()}};
    if (!scalar.empty()) {
        zero[sdfg::symbolic::symbol(scalar)] = sdfg::symbolic::zero();
    }
    auto constant = sdfg::symbolic::expand(sdfg::symbolic::subs(expr, zero));
    // A selector the offset is not affine in has a coefficient that is no integer: the symbol itself.
    auto coefficient = [&](const sdfg::symbolic::Symbol& symbol) -> sdfg::symbolic::Expression {
        auto decomposed = sdfg::symbolic::affine_decomposition(expr, symbol, true);
        return decomposed.success ? decomposed.coeff : sdfg::symbolic::Expression(symbol);
    };
    sdfg::symbolic::Expression scale = sdfg::symbolic::zero(), loop_scale = sdfg::symbolic::zero();
    if (!scalar.empty()) {
        scale = coefficient(sdfg::symbolic::symbol(scalar));
    }
    if (counter) {
        loop_scale = coefficient(trip);
    }
    auto affine = sdfg::symbolic::expand(
        sdfg::symbolic::
            add(constant,
                sdfg::symbolic::
                    add(scalar.empty() ? sdfg::symbolic::Expression(sdfg::symbolic::zero())
                                       : sdfg::symbolic::mul(scale, sdfg::symbolic::symbol(scalar)),
                        sdfg::symbolic::mul(loop_scale, trip)))
    );
    for (auto& term : std::vector<sdfg::symbolic::Expression>{constant, scale, loop_scale}) {
        if (!SymEngine::is_a<SymEngine::Integer>(*term) || !sdfg::symbolic::eq(affine, expr)) {
            legality::unsupported(
                "reading " + source + " at " + offset->__str__() + ", which is not affine in its selectors,"
            );
        }
    }
    if (!scalar.empty() && !emitted_loads_.contains(scalar)) {
        legality::unsupported("reading " + source + " at " + offset->__str__() + " before " + scalar + " is loaded");
    }
    auto buffer = std::ranges::find_if(buffers_, [&](auto& candidate) {
        return candidate.name == source;
    });
    if (buffer == buffers_.end()) {
        legality::unsupported("reading " + source + ", whose extent the module does not know, at " + offset->__str__());
    }
    auto value = [](const sdfg::symbolic::Expression& term) {
        return SymEngine::down_cast<const SymEngine::Integer&>(*term).as_int();
    };
    return {scalar, value(constant), value(scale), counter ? counter->loop : -1, value(loop_scale), buffer->elements};
}

void AxScriptCodeGenerator::emit_selected_call(
    sdfg::codegen::PrettyPrinter& out,
    const std::string& function,
    const std::string& source,
    const std::string& target,
    const sdfg::symbolic::Expression& offset,
    const std::string& extra
) {
    auto selected = selected_offset(source, offset);
    auto selector = selected.scalar.empty() ? target : selected.scalar;
    std::string buffers = source + ", " + target + ", " + STATUS +
                          (selected.scalar.empty() ? "" : ", " + selected.scalar);
    out << "with A.AICore(core=0):" << std::endl;
    out << "    A.sync(buffers=[" << buffers << "])" << std::endl;
    out << "    with A.Invoke(core=None):" << std::endl;
    out << "        A.extern(\"" << function << "\", " << source << ", " << target << ", " << STATUS << ", " << selector
        << ", " << selected.constant << ", " << selected.scale << ", " << selected.loop << ", " << selected.loop_scale
        << ", " << selected.limit << (extra.empty() ? "" : ", " + extra) << ")" << std::endl;
    out << "    A.sync(buffers=[" << buffers << "])" << std::endl;
}

void AxScriptCodeGenerator::sync_after(sdfg::codegen::PrettyPrinter& out, int64_t step_cores) const {
    // The cores run concurrently, and a step ends with a barrier among the cores it runs on, if more than one. A later
    // step on another core may read what it wrote, so a step on fewer than all cores, or outside any core region, is
    // followed by a barrier of all of them.
    if (num_cores_ <= 1 || step_cores == num_cores_) {
        return;
    }
    std::vector<std::string> cores;
    for (int64_t core = 0; core < num_cores_; ++core) {
        cores.push_back(std::to_string(core));
    }
    for (int64_t core = 0; core < num_cores_; ++core) {
        out << "with A.AICore(core=" << core << "):" << std::endl;
        out << "    A.barrier(" << join(cores) << ")" << std::endl;
    }
}

void AxScriptCodeGenerator::emit_gather(sdfg::codegen::PrettyPrinter& out, structured_control_flow::Block& block) {
    auto& gather = *lane_gather(block);
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    if (gather_on_riscv(gather)) {
        auto source = language_extension_.buffer_name(analysis::operand(block, gather, "X"));
        auto target = language_extension_.buffer_name(analysis::operand(block, gather, "Y"));
        auto runs = lane_runs(gather.selection());
        std::string arguments;
        for (size_t k = 0; k < 4; ++k) {
            auto run = k < runs.size() ? runs[k] : std::array<int64_t, 3>{0, 0, 0};
            arguments += ", " + std::to_string(run[0]) + ", " + std::to_string(run[1]) + ", " + std::to_string(run[2]);
        }
        out << "# docc: a lane gather of " << gather.rows() << " rows, on the RISC-V" << std::endl;
        out << "with A.AICore(core=0):" << std::endl;
        out << "    A.sync(buffers=[" << source << ", " << target << "])" << std::endl;
        out << "    with A.Invoke(core=None):" << std::endl;
        out << "        A.extern(\"_docc_lane_gather\", " << source << ", " << target << ", " << gather.rows() << ", "
            << gather.source_row() << ", " << gather.target_row() << ", " << runs.size() << arguments << ")"
            << std::endl;
        out << "    A.sync(buffers=[" << source << ", " << target << "])" << std::endl;
        sync_after(out, 1);
        uses_lane_gathers_ = true;
        return;
    }
    if (gather.source_row() % lanes != 0 || gather.target_row() % lanes != 0 ||
        std::ranges::any_of(gather.selection(), [](auto lane) {
            return lane < 0;
        })) {
        legality::unsupported("a lane gather other than of whole PWORD rows, each lane from one source lane");
    }
    auto k = gathers_.size();
    gathers_.emplace_back(gather.source_row(), gather.selection());
    auto view = [&](const std::string& buffer, int64_t row) {
        return "atomic.reshape(" + buffer + ", shape=(" + std::to_string(gather.rows()) + ", " +
               std::to_string(row / lanes) + "))";
    };
    // alto's script parser takes only calls without a value as statements.
    out << "_docc_gather" << k << " = axcore.swizzle("
        << view(analysis::operand(block, gather, "X"), gather.source_row()) << ", _docc_selection" << k
        << ", output=" << view(analysis::operand(block, gather, "Y"), gather.target_row()) << ")" << std::endl;
    // alto runs the swizzle on one core, unordered with the others, which read its output in the next program: every
    // core waits for it.
    sync_after(out, 0);
}

void AxScriptCodeGenerator::emit_transpose(sdfg::codegen::PrettyPrinter& out, structured_control_flow::Block& block) const {
    auto transpose = *analysis::transpose_of(block);
    auto lanes = static_cast<int64_t>(PWORD_LANES);
    auto element = analysis::declaration(sdfg_, transpose.source)->primitive_type();
    if ((element != types::PrimitiveType::Int8 && element != types::PrimitiveType::Float) ||
        transpose.rows % lanes != 0 || transpose.columns % lanes != 0 || transpose.source_row_length % lanes != 0 ||
        (transpose.source_stride % transpose.source_row_length != 0 && transpose.source_stride % lanes != 0)) {
        legality::
            unsupported("transposing " + transpose.source + " other than as an int8 or float matrix of whole PWORDs");
    }
    auto call = [&](const std::string& source, const std::string& target) {
        out << "atomic.vector_transpose(" << source << ", dim0=0, dim1=1, output=" << target << ")" << std::endl;
    };
    auto ramp = [](const std::string& base, int64_t count) {
        return "A.Ramp(" + base + ", 1, " + std::to_string(count) + ")";
    };
    // Matrices of a batch lie one after the other in the target, `rows` rows each; in the source, `columns` rows of
    // each lie below one another or side by side in the same rows, each row `row_step` rows of the buffer. Both
    // address the view of their buffer with the longest rows that rows of `length` elements are made of.
    auto view = [&](const std::string& name, int64_t length) {
        auto it = std::ranges::find_if(buffers_, [&](auto& buffer) {
            return buffer.name == name;
        });
        std::pair<std::string, int64_t> best{name, 0};
        if (it == buffers_.end() || it->row_length == 0) {
            return best;
        }
        if (length % it->row_length == 0) {
            best.second = it->row_length;
        }
        for (auto row_length : it->views) {
            if (length % row_length == 0 && row_length > best.second) {
                best = {view_name(name, row_length), row_length};
            }
        }
        return best;
    };
    auto source_view = view(transpose.source, transpose.source_row_length);
    auto& source_buffer = source_view.first;
    auto source_length = source_view.second;
    auto target_view = view(transpose.target, transpose.columns);
    auto& target_buffer = target_view.first;
    bool stacked = source_length != 0 && transpose.source_stride % source_length == 0;
    if (source_length == 0 || target_view.second != transpose.columns ||
        (!stacked && (transpose.matrices - 1) * transpose.source_stride + transpose.rows > source_length)) {
        legality::
            unsupported("transposing " + transpose.source + " whose matrices do not lie along the rows of its buffer");
    }
    auto row_step = transpose.source_row_length / source_length;
    std::string matrix;
    auto offset = [&](int64_t step, int64_t first) {
        if (matrix.empty() || step == 0) {
            return std::to_string(first);
        }
        return std::to_string(step) + "*" + matrix + (first != 0 ? " + " + std::to_string(first) : "");
    };
    auto source_row_step = stacked ? transpose.source_stride / source_length : 0;
    auto source_pword_step = stacked ? 0 : transpose.source_stride / lanes;
    auto source = [&](int64_t first_pword, int64_t pwords, int64_t first_row, int64_t rows) {
        return source_buffer + "[A.Ramp(" + offset(source_row_step, first_row * row_step) + ", " +
               std::to_string(row_step) + ", " + std::to_string(rows) + "), " +
               ramp(offset(source_pword_step, first_pword), pwords) + "]";
    };
    auto target = [&](int64_t first_row, int64_t rows, int64_t first_pword, int64_t pwords) {
        return target_buffer + "[" + ramp(offset(transpose.rows, first_row), rows) + ", " +
               ramp(std::to_string(first_pword), pwords) + "]";
    };
    auto each_matrix = [&](const std::function<void()>& emit, int64_t first_matrix, int64_t count) {
        if (transpose.matrices == 1) {
            emit();
            return;
        }
        if (count == 1) {
            matrix = std::to_string(first_matrix);
            emit();
            matrix.clear();
            return;
        }
        // alto folds a serial loop into the transposer's own loops, whose strides stay below 128 PWORDs.
        out << "for _docc_matrix in A.unroll(" << count << "):" << std::endl;
        matrix = first_matrix == 0 ? "_docc_matrix" : "(_docc_matrix + " + std::to_string(first_matrix) + ")";
        out.changeIndent(+4);
        emit();
        out.changeIndent(-4);
        matrix.clear();
    };
    // alto stages the source and the target of a call in L1 together (transpose_budget), so each call turns at most
    // `per_call` PWORD columns of the source, of `column_pwords` PWORDs of the target's rows each, into rows of the
    // target.
    auto pwords = transpose.rows / lanes;
    auto target_pwords = transpose.columns / lanes;
    auto block_bytes = lanes * lanes * static_cast<int64_t>(types::bit_width(element) / 8);
    auto blocks = std::max<int64_t>(1, arch(analysis_manager_.options()).transpose_budget() / block_bytes);
    auto column_pwords = std::min(target_pwords, blocks);
    auto per_call = std::max<int64_t>(1, blocks / column_pwords);
    auto calls = [&](int64_t first, int64_t count) {
        for (auto pword = first; pword < first + count; pword += per_call) {
            auto taken = std::min(per_call, first + count - pword);
            for (int64_t column = 0; column < target_pwords; column += column_pwords) {
                auto width = std::min(column_pwords, target_pwords - column);
                call(
                    source(pword, taken, column * lanes, width * lanes),
                    target(pword * lanes, taken * lanes, column, width)
                );
            }
        }
    };
    auto whole = [&]() {
        if (transpose.matrices == 1 && source_length == transpose.rows && pwords * target_pwords <= blocks) {
            call(source_buffer, target_buffer);
            return;
        }
        calls(0, pwords);
    };
    if (num_cores_ == 1) {
        each_matrix(whole, 0, transpose.matrices);
        return;
    }
    std::vector<std::string> cores;
    for (int64_t core = 0; core < num_cores_; ++core) {
        cores.push_back(std::to_string(core));
    }
    // alto stages the target of a call in L1 as the box from its first row to its last and writes that box back whole,
    // the rows in between too. Each core therefore writes a contiguous range of the target's rows: whole matrices of a
    // batch, or else a range of the source's PWORD columns, which become consecutive rows of the target.
    bool by_matrices = transpose.matrices > 1;
    auto units = by_matrices ? transpose.matrices : pwords;
    int64_t first = 0;
    for (int64_t core = 0; core < num_cores_; ++core) {
        auto count = units / num_cores_ + (core < units % num_cores_ ? 1 : 0);
        out << "with A.AICore(core=" << core << "):" << std::endl;
        out.changeIndent(+4);
        if (count > 0 && by_matrices) {
            each_matrix(whole, first, count);
        } else if (count > 0) {
            calls(first, count);
        }
        first += count;
        out << "A.barrier(" << join(cores) << ")" << std::endl;
        out.changeIndent(-4);
    }
}

std::string AxScriptCodeGenerator::function_definition() {
    std::vector<std::string> parameters;
    for (auto& buffer : buffers_) {
        if (!buffer.is_output && !buffer.transient) {
            parameters.push_back(buffer.name + ": A.Buffer(" + buffer_type(buffer) + ")");
        }
    }
    return "def main(" + join(parameters) + "):";
}

bool AxScriptCodeGenerator::emit_header(sdfg::codegen::PrettyPrinter& out) {
    return true;
}

bool AxScriptCodeGenerator::emit_main_source(std::ostream& out, const std::filesystem::path& header_path) {
    std::vector<std::string> arguments;
    for (auto& buffer : buffers_) {
        if (buffer.transient) {
            continue;
        }
        arguments.push_back(
            "(\"" + buffer.name + "\", \"" + (buffer.is_output ? "out" : "in") + "\", " +
            std::to_string(buffer.elements) + ", " + buffer.shape() + ")"
        );
    }
    out << "import axelera.compiler.alto.script as A" << std::endl;
    if (uses_operators_) {
        out << "from axelera.compiler.alto.axol import atomic" << std::endl;
    }
    if (!gathers_.empty()) {
        out << "from axelera.compiler.alto.axol import core as axcore" << std::endl;
        out << "import numpy as np" << std::endl;
    }
    if (uses_loops_ || language_extension_.uses_copy_rows() || language_extension_.uses_zero_rows() ||
        language_extension_.uses_tile_copies() || uses_scalar_loads_ || uses_indexed_copies_ ||
        uses_args_ || uses_element_copies_ || uses_fills_ || uses_row_spreads_ || uses_lane_gathers_) {
        out << "from axelera.compiler.alto.axol import intrinsic_registry as _docc_intrinsics" << std::endl;
        out << "from axelera.compiler.alto.axol.intrinsic_registry import FunctionArgument as _DoccArgument, "
               "FunctionArgumentType as _DoccArgumentType"
            << std::endl;
        out << std::endl;
        out << "def _docc_register(name, arguments, implementation):" << std::endl;
        out << "    # An earlier module in this process may have registered it." << std::endl;
        out << "    if not _docc_intrinsics.has(name):" << std::endl;
        out << "        _docc_intrinsics.set(name=name, arguments=arguments, implementation=implementation)"
            << std::endl;
    }
    if (uses_fills_) {
        out << std::endl;
        out << "# docc: fills of elements that are not whole PWORDs are stored by the AI cores' RISC-V." << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_fill\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"target\", "
               "\"value\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"offset\", \"rows\", "
               "\"row_stride\", \"count\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << FILL_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (checks_status_) {
        out << std::endl;
        out << "# docc: the AI cores' RISC-V report what they cannot do in " << STATUS
            << ", which the host checks after the run." << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_status_reset\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=\"status\", type=_DoccArgumentType.DLTENSOR)]," << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << REPORT_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_indexed_copies_ || uses_scalar_loads_) {
        out << std::endl;
        out << "# docc: (source, target, status) and the selected offset's terms, see emit_selected_call." << std::endl;
        out << "_docc_selected_arguments = [" << std::endl;
        out << "    _DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"source\", \"target\", "
               "\"status\", "
               "\"selector\")"
            << std::endl;
        out << "] + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"constant\", \"scale\", \"loop\", "
               "\"loop_scale\", \"limit\")]"
            << std::endl;
    }
    if (uses_indexed_copies_) {
        out << std::endl;
        out << "# docc: blocks at offsets data selects are copied by the AI cores' RISC-V." << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_indexed_copy\"," << std::endl;
        out << "    arguments=_docc_selected_arguments" << std::endl;
        out << "    + [_DoccArgument(name=\"elements\", type=_DoccArgumentType.INT64)]," << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << REPORT_SOURCE << with_loops(SELECTED_OFFSET_SOURCE)
            << INDEXED_COPY_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_indexed_stores_) {
        out << std::endl;
        out << "# docc: blocks to offsets data or a replayed loop's trip selects are copied by the AI cores' RISC-V."
            << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_indexed_store\"," << std::endl;
        out << "    arguments=_docc_selected_arguments" << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"elements\", \"block\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << REPORT_SOURCE << with_loops(SELECTED_OFFSET_SOURCE)
            << INDEXED_STORE_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_args_) {
        out << std::endl;
        out << "# docc: argmax and argsort run on the AI cores' RISC-V, as the vector unit cannot compare and select."
            << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_arg\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"x\", \"y\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"sort\", \"problems\", "
               "\"n\", "
               "\"x_problem\", \"x_step\", \"y_problem\", \"y_step\", \"uniform\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << ARG_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_lane_gathers_) {
        out << std::endl;
        out << "# docc: lanes are gathered from few runs of each row by the AI cores' RISC-V." << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_lane_gather\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"source\", "
               "\"target\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"rows\", \"source_row\", "
               "\"target_row\", \"runs\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=f\"{n}{k}\", type=_DoccArgumentType.INT64) for k in range(4) for n in "
               "(\"to\", \"from\", \"length\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << LANE_GATHER_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_row_spreads_) {
        out << std::endl;
        out << "# docc: vectors are spread into one PWORD per element, which rows read, by the AI cores' RISC-V."
            << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_row_spread\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"source\", "
               "\"target\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"first\", \"count\", \"step\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << ROW_SPREAD_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_element_copies_) {
        out << std::endl;
        out << "# docc: single elements are copied, and converted, by the AI cores' RISC-V." << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_copy_elements\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"source\", "
               "\"target\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"count\", \"from_offset\", "
               "\"from_step\", \"to_offset\", \"to_step\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << COPY_ELEMENT_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (uses_scalar_loads_) {
        out << std::endl;
        out << "# docc: scalars loaded from array elements are read and broadcast by the AI cores' RISC-V."
            << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"_docc_load_scalar\"," << std::endl;
        out << "    arguments=_docc_selected_arguments," << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << REPORT_SOURCE << with_loops(SELECTED_OFFSET_SOURCE)
            << LOAD_SCALAR_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (language_extension_.uses_copy_rows()) {
        out << std::endl;
        out << "# docc: rows that are not whole PWORDs are copied element by element on the AI cores' RISC-V."
            << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"" << COPY_ROWS << "\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"source\", "
               "\"target\")]"
            << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.UINT64) for n in (\"rows\", \"width\", "
               "\"source_offset\", \"source_stride\", \"target_offset\", \"target_stride\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << COPY_ROWS_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (language_extension_.uses_zero_rows()) {
        out << std::endl;
        out << "# docc: the elements of ragged tiles past the end of what they copy are zeroed on the AI cores' RISC-V."
            << std::endl;
        out << "_docc_register(" << std::endl;
        out << "    name=\"" << ZERO_ROWS << "\"," << std::endl;
        out << "    arguments=[_DoccArgument(name=\"target\", type=_DoccArgumentType.DLTENSOR)]" << std::endl;
        out << "    + [_DoccArgument(name=n, type=_DoccArgumentType.UINT64) for n in (\"rows\", \"width\", \"offset\", "
               "\"stride\")],"
            << std::endl;
        out << "    implementation=r\"\"\"" << CACHE_SOURCE << ZERO_ROWS_SOURCE << "\"\"\"," << std::endl;
        out << ")" << std::endl;
    }
    if (language_extension_.uses_tile_copies()) {
        out << std::endl;
        out << "# docc: the tiles of replayed loops are copied by the AI cores' RISC-V, at their trips' offsets."
            << std::endl;
        out << "_docc_tile_copy_source = r\"\"\"" << CACHE_SOURCE << with_loops(TILE_COPY_SOURCE) << "\"\"\"" << std::endl;
        out << "for _docc_core in range(" << num_cores_ << "):" << std::endl;
        out << "    _docc_register(" << std::endl;
        out << "        name=f\"_docc_tile_copy_c{_docc_core}\"," << std::endl;
        out << "        arguments=[_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"global_buffer\", "
               "\"local_buffer\")]"
            << std::endl;
        out << "        + [_DoccArgument(name=n, type=_DoccArgumentType.UINT64) for n in (\"into\",)]" << std::endl;
        out << "        + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"rows\", \"width\", \"bytes\", "
               "\"global_offset\", \"global_stride\", \"local_offset\", \"local_stride\")]"
            << std::endl;
        out << "        + [_DoccArgument(name=f\"{n}{k}\", type=t) for k in range(3) for n, t in ((\"loop\", "
               "_DoccArgumentType.UINT64), (\"scale\", _DoccArgumentType.INT64))],"
            << std::endl;
        out << "        implementation=_docc_tile_copy_source.replace(\"@CORE@\", str(_docc_core))," << std::endl;
        out << "    )" << std::endl;
    }
    if (uses_loops_) {
        // Loops in bands, whose counts divide or clamp (see TripCount), take the code that computes them; others not,
        // as the cores' code memory is small.
        bool bands = std::ranges::any_of(loop_trips_, [](auto& entry) {
            return entry.second.divisor > 1 || entry.second.cap > 0;
        });
        std::string source = std::string(bands ? "#define DOCC_LOOP_BANDS\n" : "") + CACHE_SOURCE + REPORT_SOURCE +
                             with_loops(LOOP_SOURCE);
        auto magic = std::to_string(LOOP_MAGIC);
        for (size_t at; (at = source.find("@MAGIC@")) != std::string::npos;) {
            source.replace(at, 7, magic);
        }
        out << std::endl;
        out << "# docc: sequential loops run their body once in the task stream; each core's C function replays it."
            << std::endl;
        out << "_docc_loop_source = r\"\"\"" << source << "\"\"\"" << std::endl;
        out << "for _docc_core in range(" << num_cores_ << "):" << std::endl;
        out << "    _docc_register(" << std::endl;
        out << "        name=f\"_docc_loop_c{_docc_core}\"," << std::endl;
        out << "        arguments=[_DoccArgument(name=n, type=_DoccArgumentType.UINT64) for n in (\"magic\", "
               "\"loop\", \"kind\")]"
            << std::endl;
        out << "        + [_DoccArgument(name=n, type=_DoccArgumentType.INT64) for n in (\"offset\", \"scale\", "
               "\"divisor\", \"cap\")]"
            << std::endl;
        out << "        + [_DoccArgument(name=n, type=_DoccArgumentType.UINT64) for n in (\"outer\",)]" << std::endl;
        out << "        + [_DoccArgument(name=n, type=_DoccArgumentType.DLTENSOR) for n in (\"count\", "
               "\"status\")],"
            << std::endl;
        out << "        implementation=_docc_loop_source.replace(\"@CORE@\", str(_docc_core))," << std::endl;
        out << "    )" << std::endl;
    }
    out << std::endl;
    out << "# docc: SDFG arguments in order with their element counts and PWORD buffer shapes (\"out\" buffers are "
           "returned through A.output) and AI cores used."
        << std::endl;
    out << "_docc_arguments = [" << join(arguments) << "]" << std::endl;
    std::vector<std::string> row_outputs, row_inputs;
    for (auto& buffer : buffers_) {
        if (!buffer.transient && row_results_.contains(buffer.name)) {
            (buffer.is_output ? row_outputs : row_inputs).push_back("\"" + buffer.name + "\"");
        }
    }
    if (!row_outputs.empty()) {
        out << "# docc: outputs holding a PWORD per element, the element in every lane." << std::endl;
        out << "_docc_row_result_outputs = [" << join(row_outputs) << "]" << std::endl;
    }
    if (!row_inputs.empty()) {
        out << "# docc: inputs holding a PWORD per element, which the host repeats in every lane." << std::endl;
        out << "_docc_row_result_inputs = [" << join(row_inputs) << "]" << std::endl;
    }
    std::vector<std::string> order, sources;
    std::map<std::string, std::string> public_names;
    for (size_t i = 0; i < argument_order_.size(); ++i) {
        auto& original = argument_order_[i];
        auto& generated = sdfg_.arguments()[i];
        order.push_back("\"" + original + "\"");
        public_names[generated] = original;
        if (generated != original) {
            sources.push_back("\"" + generated + "\": \"" + original + "\"");
        }
    }
    for (auto& [input, source] : input_sources_) {
        sources.push_back("\"" + input + "\": \"" + public_names.at(source) + "\"");
    }
    out << "_docc_argument_order = [" << join(order) << "]" << std::endl;
    out << "_docc_argument_sources = {" << join(sources) << "}" << std::endl;
    if (auto found = sdfg_.metadata().find(INPUT_PACKING); found != sdfg_.metadata().end()) {
        out << "_docc_input_packing = " << found->second << std::endl;
    }
    std::vector<std::string> tile_layouts;
    for (auto& buffer : buffers_) {
        if (buffer.tile_rows > 0 && !buffer.transient) {
            auto lanes = static_cast<int64_t>(PWORD_LANES);
            tile_layouts.push_back(
                "\"" + buffer.name + "\": (" + std::to_string(buffer.elements / buffer.row_length) + ", " +
                std::to_string(buffer.row_length / lanes) + ", " + std::to_string(buffer.tile_rows) + ", " +
                std::to_string(buffer.tile_length / lanes) + ")"
            );
        }
    }
    if (!tile_layouts.empty()) {
        out << "# docc: constants stored tile after tile, as (rows, PWORDs per row) of the matrix and of its tiles."
            << std::endl;
        out << "_docc_tile_layouts = {" << join(tile_layouts) << "}" << std::endl;
    }
    out << "_docc_num_cores = " << num_cores_ << std::endl;
    std::vector<std::string> trip_counts;
    for (auto& [loop, trips] : loop_trips_) {
        if (!trips.parameter.empty() && !trips.loaded) {
            trip_counts.push_back(
                "(\"" + public_names.at(trips.parameter) + "\", " + std::to_string(trips.scale) + ", " +
                std::to_string(trips.offset) + ", " + std::to_string(trips.divisor) + ")"
            );
        }
    }
    if (!trip_counts.empty()) {
        out << "# docc: sequential loops run (offset + scale * argument) // divisor times, at least once; the argument "
               "is exact up to 2**24."
            << std::endl;
        out << "_docc_trip_counts = [" << join(trip_counts) << "]" << std::endl;
    }
    auto& target = arch(analysis_manager_.options());
    out << "# docc: the generation of AI processors the module is compiled for, and alto's name of it." << std::endl;
    out << "_docc_arch = \"" << target.name() << "\"" << std::endl;
    out << "_docc_generation = \"" << target.alto_generation() << "\"" << std::endl;

    // Arguments the caller keeps the same across calls, such as prepared weights, which a loaded module keeps in DDR.
    std::set<std::string> constant;
    if (auto it = sdfg_.metadata().find(std::string(CONSTANT_ARGUMENTS)); it != sdfg_.metadata().end()) {
        std::stringstream names(it->second);
        for (std::string name; std::getline(names, name, ',');) {
            constant.insert(name);
        }
    }
    std::vector<std::string> constant_names;
    int64_t once = 0, per_call_in = 0, per_call_out = 0, state = 0;
    std::vector<std::string> state_entries;
    for (auto& [name, updates] : state_updates_) {
        std::vector<std::string> entries;
        for (auto& update : updates) {
            entries.push_back(
                "(" + std::to_string(update.row) + ", " + std::to_string(update.elements) + ", " +
                std::to_string(update.constant) + ", " + std::to_string(update.scale) + ", \"" + update.selector +
                "\", " + std::to_string(update.selector_offset) + ")"
            );
        }
        state_entries.push_back("\"" + name + "\": [" + join(entries) + "]");
    }
    if (!state_entries.empty()) {
        out << "# docc: arguments the module updates in place, which stay on the device across calls; per argument the "
               "blocks it stores, which its state rows output returns: (offset in the rows, elements, offset in the "
               "argument = constant + scale * selector[index], constant, scale, selector, index)."
            << std::endl;
        out << "_docc_state_updates = {" << join(state_entries) << "}" << std::endl;
    }
    for (auto& buffer : buffers_) {
        if (buffer.transient) {
            continue;
        }
        auto bytes = buffer.pwords() * static_cast<int64_t>(PWORD_LANES) * (types::bit_width(buffer.element) / 8);
        if (state_updates_.contains(buffer.name)) {
            state += bytes;
            int64_t rows = 0;
            for (auto& update : state_updates_.at(buffer.name)) {
                rows += update.elements;
            }
            per_call_out += rows * (types::bit_width(buffer.element) / 8);
        } else if (buffer.is_output) {
            per_call_out += bytes;
        } else if (constant.contains(public_names.contains(buffer.name) ? public_names.at(buffer.name) : buffer.name)) {
            constant_names.push_back("\"" + buffer.name + "\"");
            once += bytes;
        } else {
            per_call_in += bytes;
        }
    }
    if (!constant_names.empty()) {
        out << "# docc: arguments that stay the same across calls, uploaded to DDR once rather than with every call."
            << std::endl;
        out << "_docc_constant_arguments = [" << join(constant_names) << "]" << std::endl;
    }
    if (!constant_names.empty() || !state_updates_.empty()) {
        out << "# docc: bytes between the host and the device's DDR: the constant arguments once, the state arguments "
               "when the caller changes them, the others every call."
            << std::endl;
        out << "_docc_host_bytes = {\"once\": " << once << ", \"per_call_in\": " << per_call_in
            << ", \"per_call_out\": " << per_call_out
            << (state_updates_.empty() ? "" : ", \"state\": " + std::to_string(state)) << "}" << std::endl;
    }
    instrumentation::emit_dma_counters(out, dma_);
    if (auto plan = analysis::recorded_plan(sdfg_)) {
        out << "# docc: the scheduler's plan: its programs and the bytes their cores move between L1 and DDR or L2, "
               "which "
               "_docc_dma_bytes and _docc_l2_bytes must sum to."
            << std::endl;
        out << "_docc_plan = " << plan->to_json() << std::endl;
    }
    if (uses_operators_) {
        out << "# docc: the module manages local memory itself, which alto's tiling injection would redo." << std::endl;
        out << "_docc_tiling_injection = False" << std::endl;
    }
    auto& constants = language_extension_.constants();
    for (size_t k = 0; k < constants.size(); ++k) {
        out << AxScriptLanguageExtension::constant_name(k) << "_lanes = [";
        for (size_t lane = 0; lane < constants[k].size(); ++lane) {
            out << (lane > 0 ? ", " : "") << AxScriptLanguageExtension::float_literal(constants[k][lane]);
        }
        out << "]";
        if (constants[k].size() == 1) {
            out << " * " << PWORD_LANES;
        }
        out << std::endl;
    }
    for (size_t k = 0; k < gathers_.size(); ++k) {
        auto& [source_row, selection] = gathers_[k];
        std::vector<std::string> lanes;
        for (auto lane : selection) {
            lanes.push_back(std::to_string(lane));
        }
        out << "# docc: lane gather " << k << ": target lane j of each row takes source lane _docc_selection" << k
            << "[j].nonzero()" << std::endl;
        out << "_docc_selection" << k << " = np.eye(" << source_row << ", dtype=np.int8)[[" << join(lanes) << "]]"
            << std::endl;
    }
    append_function_source(out);
    return true;
}

bool AxScriptCodeGenerator::as_source(const std::filesystem::path& header_path, const std::filesystem::path& source_path) {
    std::ofstream ofs_source(source_path, std::ofstream::out | std::ofstream::trunc);
    if (!ofs_source.is_open()) {
        return false;
    }
    return emit_main_source(ofs_source, header_path);
}

void AxScriptCodeGenerator::append_function_source(std::ostream& ofs_source) {
    ofs_source << std::endl << std::endl << "@A.ir_module" << std::endl;
    ofs_source << "class " << this->externals_prefix_ << sdfg_.name() << ":" << std::endl;
    ofs_source << "    @A.prim_func" << std::endl;
    ofs_source << "    " << this->function_definition() << std::endl;
    ofs_source << this->main_stream_.str();
}

std::string generate_axscript(StructuredSDFG& sdfg, const Options& options) {
    auto lowered = sdfg.clone();
    sdfg::analysis::AnalysisManager analysis_manager(*lowered, options);
    auto instrumentation_plan = sdfg::codegen::InstrumentationPlan::none(*lowered);
    auto arg_capture_plan = sdfg::codegen::ArgCapturePlan::none(*lowered);
    AxScriptCodeGenerator generator(*lowered, analysis_manager, *instrumentation_plan, *arg_capture_plan);
    generator.generate();

    std::ostringstream module;
    generator.emit_main_source(module, "");
    return module.str();
}

} // namespace docc::target::axelera::codegen
