#include "sdfg/tiles/transformations/overlapped_tiling.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <set>

#include "sdfg/analysis/analysis.h"
#include "sdfg/analysis/users.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/copy_node.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/memory/layout.h"
#include "sdfg/reordering/analysis/loop_carried_dependency_analysis.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/while.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/utils.h"

namespace sdfg {
namespace transformations {

namespace {

/// The integer @p expression is, if it is one.
std::optional<int64_t> integer_of(const symbolic::Expression& expression) {
    if (expression.is_null() || !SymEngine::is_a<SymEngine::Integer>(*expression)) {
        return std::nullopt;
    }
    return SymEngine::down_cast<const SymEngine::Integer&>(*expression).as_int();
}

/// The positive constant stride of @p loop, if it has one.
std::optional<int64_t> stride_of(const structured_control_flow::StructuredLoop& loop) {
    auto stride = loop.stride();
    if (stride.is_null()) {
        return std::nullopt;
    }
    return stride->as_int();
}

/// Calls @p visit on every block, and @p header on the symbols of every loop header and branch condition, in @p node.
/// @return false if @p node holds control flow other than sequences, structured loops, branches and blocks
bool walk(
    structured_control_flow::ControlFlowNode& node,
    const std::function<void(structured_control_flow::Block&)>& visit,
    const std::function<void(const symbolic::Expression&)>& header
) {
    if (auto* block = dyn_cast<structured_control_flow::Block*>(&node)) {
        visit(*block);
        return true;
    }
    if (auto* assignments = dyn_cast<structured_control_flow::AssignmentBlock*>(&node)) {
        for (auto& [symbol, value] : assignments->assignments()) {
            header(symbol);
            header(value);
        }
        return true;
    }
    if (auto* sequence = dyn_cast<structured_control_flow::Sequence*>(&node)) {
        for (size_t i = 0; i < sequence->size(); ++i) {
            if (!walk(sequence->at(i), visit, header)) {
                return false;
            }
        }
        return true;
    }
    if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
        header(loop->init());
        header(loop->condition());
        header(loop->update());
        return walk(loop->root(), visit, header);
    }
    if (auto* branches = dyn_cast<structured_control_flow::IfElse*>(&node)) {
        for (size_t i = 0; i < branches->size(); ++i) {
            header(branches->at(i).second);
            if (!walk(branches->at(i).first, visit, header)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

/// A nested array of @p element with @p dimensions, outermost first.
std::unique_ptr<types::IType>
nested_array(const types::Scalar& element, const std::vector<symbolic::Expression>& dimensions) {
    std::unique_ptr<types::IType> type = std::make_unique<types::Scalar>(element);
    for (auto dimension = dimensions.rbegin(); dimension != dimensions.rend(); ++dimension) {
        type = std::make_unique<types::Array>(*type, *dimension);
    }
    return type;
}

/// @p indices of an element of @p layout, linearized: its offset plus each index times its stride.
symbolic::Expression linearized(const math::tensor::TensorLayout& layout, const symbolic::MultiExpression& indices) {
    symbolic::Expression linear = layout.offset();
    for (size_t d = 0; d < indices.size(); ++d) {
        linear = symbolic::add(linear, symbolic::mul(layout.strides().at(d), indices.at(d)));
    }
    return linear;
}

/// @p indices of an element of a dense row-major array of @p shape, linearized.
symbolic::Expression dense(const symbolic::MultiExpression& shape, const symbolic::MultiExpression& indices) {
    symbolic::Expression linear = symbolic::zero();
    for (size_t d = 0; d < indices.size(); ++d) {
        linear = symbolic::add(symbolic::mul(linear, shape.at(d)), indices.at(d));
    }
    return linear;
}

} // namespace

OverlappedTiling::OverlappedTiling(
    structured_control_flow::StructuredLoop& time_loop,
    size_t width,
    size_t height,
    bool uniform,
    bool staged,
    std::optional<int64_t> origin
)
    : time_loop_(time_loop), width_(width), height_(height), uniform_(uniform), staged_(staged), origin_(origin) {
}

std::string OverlappedTiling::name() const {
    return "OverlappedTiling";
}

bool OverlappedTiling::can_be_applied(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    steps_.clear();
    buffered_.clear();
    if (width_ < 1 || height_ < 1 || !dynamic_cast<structured_control_flow::For*>(&time_loop_) ||
        stride_of(time_loop_) != 1 ||
        dynamic_cast<structured_control_flow::Sequence*>(time_loop_.get_parent()) == nullptr) {
        return false;
    }
    auto& sdfg = builder.subject();
    auto time = time_loop_.indvar();
    auto& body = time_loop_.root();
    if (body.size() == 0) {
        return false;
    }

    // The steps: loop nests whose counters and accesses do not use the time loop's counter.
    for (size_t s = 0; s < body.size(); ++s) {
        auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(s));
        if (loop == nullptr || stride_of(*loop) != 1 || loop->canonical_bound().is_null()) {
            return false;
        }
        steps_.push_back({loop, 0, 0});
    }
    bool uses_time = false;
    std::set<std::string> written;
    bool structured = walk(
        body,
        [&](structured_control_flow::Block& block) {
            auto& dataflow = block.dataflow();
            for (auto& memlet : dataflow.edges()) {
                for (auto& index : memlet.subset()) {
                    uses_time |= symbolic::uses(index, time->get_name());
                }
            }
            for (auto* library : dataflow.library_nodes()) {
                uses_time |= library->symbols().contains(time);
            }
            for (auto* access : dataflow.data_nodes()) {
                if (dataflow.in_degree(*access) > 0) {
                    written.insert(access->data());
                }
            }
        },
        [&](const symbolic::Expression& expression) {
            uses_time |= symbolic::uses(expression, time->get_name());
        }
    );
    if (!structured || uses_time || written.empty()) {
        return false;
    }

    // Scalars a step writes are temporaries of its iterations, which tiles may recompute: local to its body, and
    // written before they are read in every iteration.
    auto& users = analysis_manager.get<analysis::Users>();
    auto& dependences = analysis_manager.get<reordering::LoopCarriedDependencyAnalysis>();
    for (auto& step : steps_) {
        auto locals = users.locals(step.loop->root());
        auto read_first = dependences.read_before_written(*step.loop);
        analysis::UsersView view(users, *step.loop);
        for (auto& container : written) {
            if (sdfg.kind(container) != types::TypeID::Scalar || view.writes(container).empty()) {
                continue;
            }
            if (!locals.contains(container) || !read_first || read_first->contains(container)) {
                return false;
            }
        }
    }
    std::erase_if(written, [&](const std::string& container) {
        return sdfg.kind(container) == types::TypeID::Scalar;
    });
    if (written.empty()) {
        return false;
    }

    // Every access of a container the steps write: a computational memlet that indexes the container's tiled dimension
    // by the step's outermost counter at a constant offset, and no other dimension by it.
    auto& mla = analysis_manager.get<memory::LayoutAnalysis>();
    std::map<std::string, Buffered> buffered;
    std::map<std::string, std::vector<std::pair<size_t, int64_t>>> reads; // per container: (step, offset)
    for (size_t s = 0; s < steps_.size(); ++s) {
        auto counter = steps_[s].loop->indvar();
        bool valid = true;
        std::optional<int64_t> step_write;
        walk(
            *steps_[s].loop,
            [&](structured_control_flow::Block& block) {
                auto& dataflow = block.dataflow();
                for (auto* access : dataflow.data_nodes()) {
                    if (!written.contains(access->data())) {
                        continue;
                    }
                    auto container = access->data();
                    std::vector<std::pair<const data_flow::Memlet*, bool>> memlets;
                    for (auto& memlet : dataflow.out_edges(*access)) {
                        memlets.push_back({&memlet, false});
                    }
                    for (auto& memlet : dataflow.in_edges(*access)) {
                        memlets.push_back({&memlet, true});
                    }
                    for (auto& [memlet, write] : memlets) {
                        auto* tasklet_side = write ? &memlet->src() : &memlet->dst();
                        if (memlet->type() != data_flow::MemletType::Computational ||
                            dynamic_cast<const data_flow::AccessNode*>(tasklet_side) ||
                            dynamic_cast<const data_flow::LibraryNode*>(tasklet_side)) {
                            valid = false;
                            return;
                        }
                        auto* delinearized = mla.access(*memlet);
                        auto accessed = memlet->result_type(sdfg);
                        auto* scalar = dynamic_cast<const types::Scalar*>(accessed.get());
                        if (delinearized == nullptr || scalar == nullptr) {
                            valid = false;
                            return;
                        }
                        std::optional<size_t> dimension;
                        std::optional<int64_t> offset;
                        for (size_t d = 0; d < delinearized->min_subset.size(); ++d) {
                            auto& index = delinearized->min_subset[d];
                            if (!symbolic::uses(index, counter->get_name())) {
                                continue;
                            }
                            auto decomposition = symbolic::affine_decomposition(index, counter);
                            if (dimension || !decomposition.success || integer_of(decomposition.coeff) != 1 ||
                                !integer_of(decomposition.offset)) {
                                valid = false;
                                return;
                            }
                            dimension = d;
                            offset = integer_of(decomposition.offset);
                        }
                        if (!dimension) {
                            valid = false;
                            return;
                        }
                        auto [entry, inserted] = buffered.try_emplace(container);
                        auto& info = entry->second;
                        if (!delinearized->first_dim_bounded && *dimension != 0) {
                            valid = false;
                            return;
                        }
                        if (inserted) {
                            info.container = container;
                            info.dimension = *dimension;
                            info.layout = delinearized->layout;
                            info.element = scalar->primitive_type();
                        } else if (info.dimension != *dimension || info.element != scalar->primitive_type() ||
                                   info.layout.dims() != delinearized->layout.dims()) {
                            valid = false;
                            return;
                        }
                        info.accesses.push_back({s, *offset});
                        if (write) {
                            if ((step_write && *step_write != *offset)) {
                                valid = false;
                                return;
                            }
                            step_write = offset;
                        } else {
                            reads[container].push_back({s, *offset});
                        }
                    }
                }
            },
            [](const symbolic::Expression&) {
            }
        );
        if (!valid || !step_write) {
            return false;
        }
        steps_[s].write_offset = *step_write;
    }

    // One element space: every container's writes, by any step, at the same offset of their step's counter.
    for (auto& [container, info] : buffered) {
        std::optional<int64_t> offset;
        for (auto& step : steps_) {
            bool writes = false;
            walk(
                *step.loop,
                [&](structured_control_flow::Block& block) {
                    for (auto* access : block.dataflow().data_nodes()) {
                        writes |= access->data() == container && block.dataflow().in_degree(*access) > 0;
                    }
                },
                [](const symbolic::Expression&) {
                }
            );
            if (writes) {
                if (offset && *offset != step.write_offset) {
                    return false;
                }
                offset = step.write_offset;
            }
        }
        info.write_offset = offset.value_or(steps_.front().write_offset);
    }
    for (auto& [container, info] : buffered) {
        if (info.write_offset != buffered.begin()->second.write_offset) {
            return false;
        }
    }
    for (auto& [container, accesses] : reads) {
        for (auto& [s, offset] : accesses) {
            steps_[s].radius = std::max(steps_[s].radius, std::abs(offset - steps_[s].write_offset));
        }
    }
    for (auto& [container, info] : buffered) {
        buffered_.push_back(info);
    }
    // Tiles from the origin on cover every element the steps compute.
    if (origin_) {
        for (auto& step : steps_) {
            auto low = symbolic::constant(symbolic::add(step.loop->init(), symbolic::integer(step.write_offset)));
            if (!low || *low < *origin_) {
                return false;
            }
        }
    }
    return true;
}

void OverlappedTiling::apply(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    if (!can_be_applied(builder, analysis_manager)) {
        throw InvalidSDFGException("OverlappedTiling: not applicable");
    }
    auto& sdfg = builder.subject();
    auto& mla = analysis_manager.get<memory::LayoutAnalysis>();
    auto debug_info = time_loop_.debug_info();
    auto time = time_loop_.indvar();
    auto H = symbolic::integer(static_cast<int64_t>(height_));
    auto W = symbolic::integer(static_cast<int64_t>(width_));
    int64_t total = 0;
    for (auto& step : steps_) {
        total += step.radius;
    }
    // A tile's buffers hold its rows and those the band's first step reads around them.
    auto halo = symbolic::integer(static_cast<int64_t>(height_) * total);

    auto band = symbolic::symbol(builder.find_new_name(time->get_name() + "_band"));
    builder.copy_container(sdfg, time->get_name(), ContainerRole::Transient, band->get_name());
    auto counter = symbolic::symbol(builder.find_new_name("_tile"));
    builder.add_container(counter->get_name(), types::Scalar(types::PrimitiveType::Int64));

    // The element range the steps compute, in the element space of their writes.
    symbolic::Expression first = SymEngine::null;
    symbolic::Expression last = SymEngine::null;
    std::vector<symbolic::Expression> lows;
    std::vector<symbolic::Expression> highs;
    for (auto& step : steps_) {
        auto shift = symbolic::integer(step.write_offset);
        lows.push_back(step.loop->init());
        highs.push_back(step.loop->canonical_bound());
        auto low = symbolic::add(step.loop->init(), shift);
        auto high = symbolic::add(step.loop->canonical_bound(), shift);
        first = first.is_null() ? low : symbolic::min(first, low);
        last = last.is_null() ? high : symbolic::max(last, high);
    }

    // The tile map counts from 0 in steps of W: its tile's first element is the origin, by default first, plus its
    // counter.
    auto origin = origin_ ? symbolic::Expression(symbolic::integer(*origin_)) : first;
    symbolic::Expression tile = symbolic::add(origin, counter);
    auto base = symbolic::sub(tile, halo);

    // The rows of each container the steps access: the dimensions other than the tiled one are those of its layout.
    std::map<std::string, std::pair<symbolic::Expression, symbolic::Expression>> rows;
    for (auto& info : buffered_) {
        symbolic::Expression low = SymEngine::null;
        symbolic::Expression high = SymEngine::null;
        for (auto& [s, offset] : info.accesses) {
            auto shift = symbolic::integer(offset);
            auto from = symbolic::add(lows[s], shift);
            auto to = symbolic::add(highs[s], shift);
            low = low.is_null() ? from : symbolic::min(low, from);
            high = high.is_null() ? to : symbolic::max(high, to);
        }
        rows[info.container] = {low, high};
    }

    // Redirect the steps' accesses of the written containers to the tiles' buffers, rows rebased to the tile's first.
    std::map<std::string, std::string> buffer_names;
    std::map<std::string, std::unique_ptr<types::IType>> buffer_types;
    std::map<std::string, symbolic::MultiExpression> shapes;
    for (auto& info : buffered_) {
        symbolic::MultiExpression shape;
        for (size_t d = 0; d < info.layout.dims(); ++d) {
            shape.push_back(
                d == info.dimension ? symbolic::add(W, symbolic::mul(symbolic::integer(2), halo))
                                    : info.layout.shape().at(d)
            );
        }
        auto name = builder.find_new_name("__ot_buf_" + info.container);
        auto type = nested_array(types::Scalar(info.element), shape);
        if (!staged_) {
            builder.add_container(name, *type);
        }
        buffer_names[info.container] = name;
        buffer_types[info.container] = std::move(type);
        // The shadow's rows count from 0 to the last the steps access.
        auto shape_of_shadow = info.layout.shape();
        shape_of_shadow.at(info.dimension) = rows.at(info.container).second;
        shapes[info.container] = shape_of_shadow;
    }
    struct Rewrite {
        data_flow::Memlet* memlet;
        data_flow::Subset subset;
    };
    std::vector<Rewrite> rewrites;
    std::vector<data_flow::AccessNode*> renamed;
    for (auto& step : steps_) {
        if (staged_) {
            break;
        }
        walk(
            *step.loop,
            [&](structured_control_flow::Block& block) {
                auto& dataflow = block.dataflow();
                for (auto* access : dataflow.data_nodes()) {
                    auto found = buffer_names.find(access->data());
                    if (found == buffer_names.end()) {
                        continue;
                    }
                    auto& info = *std::find_if(buffered_.begin(), buffered_.end(), [&](auto& b) {
                        return b.container == access->data();
                    });
                    auto rebase = [&](data_flow::Memlet& memlet) {
                        auto indices = mla.access(memlet)->min_subset;
                        indices.at(info.dimension) = symbolic::sub(indices.at(info.dimension), base);
                        rewrites.push_back({&memlet, indices});
                    };
                    for (auto& memlet : dataflow.out_edges(*access)) {
                        rebase(memlet);
                    }
                    for (auto& memlet : dataflow.in_edges(*access)) {
                        rebase(memlet);
                    }
                    renamed.push_back(access);
                }
            },
            [](const symbolic::Expression&) {
            }
        );
    }
    for (auto& rewrite : rewrites) {
        auto container = dynamic_cast<const data_flow::AccessNode*>(&rewrite.memlet->src());
        if (container == nullptr || !buffer_names.contains(container->data())) {
            container = dynamic_cast<const data_flow::AccessNode*>(&rewrite.memlet->dst());
        }
        rewrite.memlet->set_subset(rewrite.subset);
        rewrite.memlet->set_base_type(*buffer_types.at(container->data()));
    }
    for (auto* access : renamed) {
        access->data(buffer_names.at(access->data()));
    }

    // Each step computes, at time t, the rows the steps after it still read until the band ends.
    auto remaining = uniform_ ? symbolic::sub(H, symbolic::one())
                              : symbolic::sub(symbolic::sub(symbolic::add(band, H), symbolic::one()), time);
    int64_t after = total;
    for (size_t s = 0; s < steps_.size(); ++s) {
        auto& step = steps_[s];
        after -= step.radius;
        auto reach = symbolic::add(symbolic::mul(remaining, symbolic::integer(total)), symbolic::integer(after));
        auto shift = symbolic::integer(step.write_offset);
        auto counter = step.loop->indvar();
        auto init = symbolic::max(lows[s], symbolic::sub(symbolic::sub(tile, reach), shift));
        auto condition = symbolic::
            And(symbolic::Lt(counter, highs[s]),
                symbolic::Lt(counter, symbolic::sub(symbolic::add(symbolic::add(tile, W), reach), shift)));
        builder.update_loop(*step.loop, counter, condition, init, step.loop->update());
    }

    // for band: map tile: { copy in; time loop over the band; copy out }; copy back
    auto& parent = static_cast<structured_control_flow::Sequence&>(*time_loop_.get_parent());
    auto band_condition = symbolic::subs(time_loop_.condition(), time, band);
    auto& band_loop = builder.add_for_before(
        parent, time_loop_, band, band_condition, time_loop_.init(), symbolic::add(band, H), debug_info
    );
    auto& tiles = builder.add_map(
        band_loop.root(),
        counter,
        symbolic::Lt(counter, symbolic::sub(last, origin)),
        symbolic::zero(),
        symbolic::add(counter, W),
        structured_control_flow::ScheduleType_Sequential::create(),
        debug_info
    );

    // A nest of maps over @p ranges (per dimension, [low, high)), with @p body for its innermost element.
    auto nest =
        [&](structured_control_flow::Sequence& scope,
            const std::string& prefix,
            const std::vector<std::pair<symbolic::Expression, symbolic::Expression>>& ranges,
            const std::function<void(structured_control_flow::Block&, const symbolic::MultiExpression&)>& body) {
            structured_control_flow::Sequence* current = &scope;
            symbolic::MultiExpression counters;
            for (size_t d = 0; d < ranges.size(); ++d) {
                auto counter = symbolic::symbol(builder.find_new_name(prefix + std::to_string(d)));
                builder.add_container(counter->get_name(), types::Scalar(types::PrimitiveType::Int64));
                // Counting from 0, as targets that run maps as fixed tasks need.
                auto& map = builder.add_map(
                    *current,
                    counter,
                    symbolic::Lt(counter, symbolic::sub(ranges[d].second, ranges[d].first)),
                    symbolic::zero(),
                    symbolic::add(counter, symbolic::one()),
                    structured_control_flow::ScheduleType_Sequential::create(),
                    debug_info
                );
                counters.push_back(symbolic::add(ranges[d].first, counter));
                current = &map.root();
            }
            body(builder.add_block(*current, {}, debug_info), counters);
        };
    // Copies element @p from of @p source into element @p to of @p target.
    auto copy = [&](structured_control_flow::Block& block,
                    const std::string& source,
                    const data_flow::Subset& from,
                    const types::IType& source_type,
                    const std::string& target,
                    const data_flow::Subset& to,
                    const types::IType& target_type) {
        auto& in = builder.add_access(block, source, debug_info);
        auto& out = builder.add_access(block, target, debug_info);
        auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"}, debug_info);
        builder.add_computational_memlet(block, in, tasklet, "_in", from, source_type, debug_info);
        builder.add_computational_memlet(block, tasklet, "_out", out, to, target_type, debug_info);
    };

    // The containers as the steps accessed them, and their shadows: dense arrays on the heap.
    std::map<std::string, std::string> shadow_names;
    std::map<std::string, std::unique_ptr<types::IType>> shadow_types;
    std::vector<std::tuple<std::string, types::PrimitiveType, symbolic::Expression>> allocations;
    for (auto& info : buffered_) {
        auto name = builder.find_new_name("__ot_shadow_" + info.container);
        std::unique_ptr<types::IType> type = std::make_unique<types::Pointer>(types::Scalar(info.element));
        builder.add_container(name, *type);
        shadow_types[info.container] = std::move(type);
        shadow_names[info.container] = name;
        symbolic::Expression elements = symbolic::one();
        for (auto& extent : shapes.at(info.container)) {
            elements = symbolic::mul(elements, extent);
        }
        allocations.push_back(
            {name, info.element, symbolic::mul(elements, types::get_type_size(types::Scalar(info.element), false))}
        );
    }
    // An element of a container as the steps accessed it: through a pointer, linearized, else by its array type.
    auto element_of = [&](const Buffered& info, const symbolic::MultiExpression& indices) {
        if (sdfg.kind(info.container) == types::TypeID::Pointer) {
            return data_flow::Subset{linearized(info.layout, indices)};
        }
        return data_flow::Subset(indices.begin(), indices.end());
    };
    auto type_of = [&](const Buffered& info) -> std::unique_ptr<types::IType> {
        if (sdfg.kind(info.container) == types::TypeID::Pointer) {
            return std::make_unique<types::Pointer>(types::Scalar(info.element));
        }
        return sdfg.type(info.container).clone();
    };

    for (auto& info : buffered_) {
        if (staged_) {
            break;
        }
        types::Pointer pointer(types::Scalar(info.element));
        auto& shape = shapes.at(info.container);
        std::vector<std::pair<symbolic::Expression, symbolic::Expression>> ranges;
        for (size_t d = 0; d < shape.size(); ++d) {
            if (d == info.dimension) {
                auto& [low, high] = rows.at(info.container);
                ranges.push_back(
                    {symbolic::max(low, base), symbolic::min(high, symbolic::add(symbolic::add(tile, W), halo))}
                );
            } else {
                ranges.push_back({symbolic::zero(), shape.at(d)});
            }
        }
        nest(
            tiles.root(),
            "_ot_in",
            ranges,
            [&](structured_control_flow::Block& block, const symbolic::MultiExpression& at) {
                auto local = at;
                local.at(info.dimension) = symbolic::sub(at.at(info.dimension), base);
                copy(
                    block,
                    info.container,
                    element_of(info, at),
                    *type_of(info),
                    buffer_names.at(info.container),
                    local,
                    *buffer_types.at(info.container)
                );
            }
        );
    }
    builder.move_child(parent, parent.index(time_loop_), tiles.root());
    if (uniform_) {
        // The steps do not use the time counter: it counts a band's steps from 0, at most H, so that the band's loop
        // runs the same body in every band but the last, which ends where the time loop did.
        builder.update_loop(
            time_loop_,
            time,
            symbolic::And(symbolic::Lt(time, H), symbolic::subs(time_loop_.condition(), time, symbolic::add(time, band))),
            symbolic::zero(),
            time_loop_.update()
        );
    } else {
        builder.update_loop(
            time_loop_,
            time,
            symbolic::And(time_loop_.condition(), symbolic::Lt(time, symbolic::add(band, H))),
            band,
            time_loop_.update()
        );
    }
    owned_.clear();
    for (auto& info : buffered_) {
        auto& [low, high] = rows.at(info.container);
        owned_.push_back(
            {info.container,
             shadow_names.at(info.container),
             info.dimension,
             symbolic::max(low, tile),
             symbolic::min(high, symbolic::min(last, symbolic::add(tile, W))),
             W}
        );
    }
    for (auto& info : buffered_) {
        if (staged_) {
            break;
        }
        types::Pointer pointer(types::Scalar(info.element));
        auto& shape = shapes.at(info.container);
        std::vector<std::pair<symbolic::Expression, symbolic::Expression>> ranges;
        for (size_t d = 0; d < shape.size(); ++d) {
            if (d == info.dimension) {
                auto& [low, high] = rows.at(info.container);
                ranges.push_back(
                    {symbolic::max(low, tile), symbolic::min(high, symbolic::min(last, symbolic::add(tile, W)))}
                );
            } else {
                ranges.push_back({symbolic::zero(), shape.at(d)});
            }
        }
        nest(
            tiles.root(),
            "_ot_out",
            ranges,
            [&](structured_control_flow::Block& block, const symbolic::MultiExpression& at) {
                auto local = at;
                local.at(info.dimension) = symbolic::sub(at.at(info.dimension), base);
                copy(
                    block,
                    buffer_names.at(info.container),
                    local,
                    *buffer_types.at(info.container),
                    shadow_names.at(info.container),
                    {dense(shape, at)},
                    pointer
                );
            }
        );
    }
    for (auto& info : buffered_) {
        types::Pointer pointer(types::Scalar(info.element));
        auto& shape = shapes.at(info.container);
        // Where the target stages the tiles and the container is laid out densely by rows of the tiled dimension, the
        // rows go back as one copy of the span they cover, which targets move as they are (a DMA) rather than
        // computing them again.
        bool dense_rows = staged_ && info.dimension == 0 && symbolic::eq(info.layout.offset(), symbolic::zero());
        symbolic::Expression row = symbolic::one();
        for (size_t d = shape.size(); d-- > 1;) {
            dense_rows &= symbolic::eq(info.layout.strides().at(d), row);
            row = symbolic::mul(row, shape.at(d));
        }
        if (dense_rows) {
            auto& [low, high] = rows.at(info.container);
            auto from = symbolic::max(low, first);
            auto span = symbolic::mul(symbolic::sub(symbolic::min(high, last), from), row);
            math::tensor::TensorLayout layout({span}, {symbolic::one()}, symbolic::mul(from, row));
            auto& block = builder.add_block(band_loop.root(), {}, debug_info);
            auto& node = builder.add_library_node<math::tensor::TensorCopyNode>(block, debug_info, layout, layout);
            builder.add_computational_memlet(
                block,
                builder.add_access(block, shadow_names.at(info.container), debug_info),
                node,
                "X",
                {},
                types::Tensor(types::Scalar(info.element), layout),
                debug_info
            );
            builder.add_computational_memlet(
                block,
                builder.add_access(block, info.container, debug_info),
                node,
                "Y",
                {},
                types::Tensor(types::Scalar(info.element), layout),
                debug_info
            );
            continue;
        }
        std::vector<std::pair<symbolic::Expression, symbolic::Expression>> ranges;
        for (size_t d = 0; d < shape.size(); ++d) {
            if (d == info.dimension) {
                auto& [low, high] = rows.at(info.container);
                ranges.push_back({symbolic::max(low, first), symbolic::min(high, last)});
            } else {
                ranges.push_back({symbolic::zero(), shape.at(d)});
            }
        }
        nest(
            band_loop.root(),
            "_ot_back",
            ranges,
            [&](structured_control_flow::Block& block, const symbolic::MultiExpression& at) {
                copy(
                    block,
                    shadow_names.at(info.container),
                    {dense(shape, at)},
                    pointer,
                    info.container,
                    element_of(info, at),
                    *type_of(info)
                );
            }
        );
    }

    // The shadows live on the heap around the band loop: every tile writes its rows of them.
    for (auto& [name, element, bytes] : allocations) {
        types::Pointer typed{types::Scalar(element)};
        auto& alloc_block = builder.add_block_before(parent, band_loop, debug_info);
        auto& allocated = builder.add_access(alloc_block, name, debug_info);
        auto& malloc = builder.add_library_node<stdlib::MallocNode>(alloc_block, debug_info, bytes);
        builder.add_computational_memlet(alloc_block, malloc, "_ret", allocated, {}, typed, debug_info);
        auto& free_block = builder.add_block_after(parent, band_loop, debug_info);
        auto& released = builder.add_access(free_block, name, debug_info);
        auto& free = builder.add_library_node<stdlib::FreeNode>(free_block, debug_info);
        builder.add_computational_memlet(
            free_block, released, free, "_ptr", {}, types::Pointer(types::Scalar(types::PrimitiveType::Void)), debug_info
        );
    }

    band_loop_ = &band_loop;
    tile_map_ = &tiles;
    analysis_manager.invalidate_all();
}

void OverlappedTiling::to_json(nlohmann::json& j) const {
    j["transformation_type"] = this->name();
    j["parameters"] = {{"width", width_}, {"height", height_}, {"uniform", uniform_}, {"staged", staged_}};
    if (origin_) {
        j["parameters"]["origin"] = *origin_;
    }
    j["subgraph"] = {{"0", {{"element_id", time_loop_.element_id()}, {"type", "for"}}}};
}

OverlappedTiling OverlappedTiling::from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
    auto loop_id = desc["subgraph"]["0"]["element_id"].get<size_t>();
    auto* loop = dynamic_cast<structured_control_flow::StructuredLoop*>(builder.find_element_by_id(loop_id));
    if (loop == nullptr) {
        throw InvalidTransformationDescriptionException("Element with ID " + std::to_string(loop_id) + " is not a loop.");
    }
    return OverlappedTiling(
        *loop,
        desc["parameters"]["width"].get<size_t>(),
        desc["parameters"]["height"].get<size_t>(),
        desc["parameters"].value("uniform", false),
        desc["parameters"].value("staged", false),
        desc["parameters"].contains("origin") ? std::optional<int64_t>(desc["parameters"]["origin"].get<int64_t>())
                                              : std::nullopt
    );
}

structured_control_flow::StructuredLoop* OverlappedTiling::band_loop() const {
    return band_loop_;
}

structured_control_flow::Map* OverlappedTiling::tile_map() const {
    return tile_map_;
}

int64_t OverlappedTiling::radius() const {
    int64_t total = 0;
    for (auto& step : steps_) {
        total += step.radius;
    }
    return total;
}

} // namespace transformations
} // namespace sdfg
