#pragma once

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sdfg/data_flow/library_nodes/math/blas/blas_node.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_control_flow/for.h"
#include "sdfg/structured_control_flow/if_else.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/return.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/structured_control_flow/structured_loop.h"
#include "sdfg/structured_control_flow/while.h"

namespace sdfg {
namespace analysis {

template<typename T>
struct DataFlowState {
    using ExposedType = T;

    virtual ~DataFlowState() = default;

    /// The set entering the node, as of the last solve.
    virtual const T& incoming() const = 0;
    virtual void set_incoming(const T& incoming) = 0;

    /// The set leaving the node in forward direction, as of the last solve.
    virtual const T& forward_exposed() const = 0;
    virtual void set_forward_exposed(const T& forward_exposed) = 0;

    /// Applies the node's own gens and kills to @p exposed: a leaf's effect, or the uses in a loop header or branch
    /// condition.
    virtual void transfer(T& exposed) const = 0;

    /// Called once per leaf after the analysis converged, with incoming() final: report results derived from it here,
    /// not in transfer(), which runs on intermediate sets while loops converge.
    virtual void finalize() {
    }
};

using ElementId = sdfg::ElementId;

/**
 * State whose facts are keyed by element id. Facts must hold on every path (a must analysis): joins keep only facts
 * present with the same value on all incoming paths. T provides `bool same_fact(const T&) const`.
 */
template<typename T, typename I>
struct ElementIdMapDataFlowState : public DataFlowState<std::unordered_map<ElementId, T>> {
    using ExposedType = DataFlowState<std::unordered_map<ElementId, T>>::ExposedType;

protected:
    ExposedType incoming_;
    ExposedType forward_exposed_;

public:
    const ExposedType& incoming() const override {
        return incoming_;
    }
    void set_incoming(const ExposedType& incoming) override {
        incoming_ = incoming;
    }
    const ExposedType& forward_exposed() const override {
        return forward_exposed_;
    }
    void set_forward_exposed(const ExposedType& forward_exposed) override {
        forward_exposed_ = forward_exposed;
    }
    void transfer(ExposedType& exposed) const override {
        apply_kills_and_changes(exposed);
    }

    static ExposedType empty_in() {
        return ExposedType();
    }

    /// Keeps in @p merge_into only the facts @p other holds as well.
    static void meet(ExposedType& merge_into, const ExposedType& other) {
        for (auto it = merge_into.begin(); it != merge_into.end();) {
            auto found = other.find(it->first);
            if (found == other.end() || !it->second.same_fact(found->second)) {
                it = merge_into.erase(it);
            } else {
                ++it;
            }
        }
    }

    static bool equal(const ExposedType& a, const ExposedType& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (auto& [key, value] : a) {
            auto found = b.find(key);
            if (found == b.end() || !value.same_fact(found->second)) {
                return false;
            }
        }
        return true;
    }

    virtual void apply_kills_and_changes(ExposedType& exposed) const = 0;
};

/**
 * @brief Base class for forward must data-flow analyses over structured control flow.
 *
 * The analysis walks the structured CFG tree (Sequence, Block, IfElse, StructuredLoop, While, Return, Break,
 * Continue) in forward order and propagates sets of facts with the gen/kill framework:
 *
 *     out(n) = gen(n) ∪ (in(n) − kill(n))
 *
 * Facts hold on every path: joins (after branches, at loop headers and exits) meet the incoming sets
 * (`State::meet`). A loop header meets the entry with the sets reaching it from the end of the body and from each
 * continue, and is iterated to a fixed point; a loop exit meets the header with each break. Return, break and
 * continue also fall through to their successors in the sequence, which only adds paths and stays sound.
 *
 * **Usage:**
 *
 * 1. Derive per-node State from DataFlowState<T> or ElementIdMapDataFlowState<S>, implementing the static functions
 *    empty_in(), meet(a, b) and equal(a, b).
 * 2. Derive from `ForwardStructuredDataFlowAnalysis<YourStateType>`.
 * 3. Implement create_initial_state(node) to fill the per-node gen & kill lists.
 * 4. Optionally override `boundary` to provide the initial set that flows into the root of the tree.
 * 5. Call `run_forward(root_sequence)`. Afterwards query `state(node)` for any visited node.
 */
template<typename State>
class ForwardStructuredDataFlowAnalysis {
public:
    virtual ~ForwardStructuredDataFlowAnalysis() = default;

    using ExposedType = typename State::ExposedType;

    /**
     * @brief Runs the analysis to a fixed point from the given root sequence, then finalizes every leaf in program
     * order.
     * @param root Typically `sdfg.root()`.
     */
    void run_forward(structured_control_flow::Sequence& root) {
        solve(root, boundary());
        finalize(root);
    }

    const State& state(const structured_control_flow::ControlFlowNode& node) const {
        return *states_.at(&node);
    }

    bool has_state(const structured_control_flow::ControlFlowNode& node) const {
        return states_.contains(&node);
    }

protected:
    State& get_or_create_state(const structured_control_flow::ControlFlowNode& node) {
        auto& ptr = states_[&node];
        if (!ptr) {
            ptr = create_initial_state(node);
        }
        return *ptr;
    }

    virtual std::unique_ptr<State> create_initial_state(const structured_control_flow::ControlFlowNode& node) = 0;

    /// The set flowing into the root. Default: empty set.
    virtual ExposedType boundary() {
        return State::empty_in();
    }

private:
    /// The sets reaching the header of the innermost loop from its continues, and its exit from its breaks.
    struct LoopExits {
        std::optional<ExposedType> continues;
        std::optional<ExposedType> breaks;
    };

    std::unordered_map<const structured_control_flow::ControlFlowNode*, std::unique_ptr<State>> states_;
    std::vector<LoopExits> loops_;

    static void meet_into(std::optional<ExposedType>& into, const ExposedType& other) {
        if (into) {
            State::meet(*into, other);
        } else {
            into = other;
        }
    }

    ExposedType solve(structured_control_flow::ControlFlowNode& node, const ExposedType& in) {
        if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            return solve(*seq, in);
        }
        if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(&node)) {
            return solve(*if_else, in);
        }
        if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            return solve_loop(*loop, loop->root(), in);
        }
        if (auto* loop = dyn_cast<structured_control_flow::While*>(&node)) {
            return solve_loop(*loop, loop->root(), in);
        }
        if (dyn_cast<structured_control_flow::Break*>(&node) && !loops_.empty()) {
            meet_into(loops_.back().breaks, in);
        } else if (dyn_cast<structured_control_flow::Continue*>(&node) && !loops_.empty()) {
            meet_into(loops_.back().continues, in);
        }

        auto& state = get_or_create_state(node);
        state.set_incoming(in);
        ExposedType out = in;
        state.transfer(out);
        state.set_forward_exposed(out);
        return out;
    }

    ExposedType solve(structured_control_flow::Sequence& seq, const ExposedType& in) {
        auto& state = get_or_create_state(seq);
        state.set_incoming(in);
        ExposedType current = in;
        for (size_t i = 0; i < seq.size(); ++i) {
            current = solve(seq.at(i), current);
        }
        state.set_forward_exposed(current);
        return current;
    }

    ExposedType solve(structured_control_flow::IfElse& if_else, const ExposedType& in) {
        auto& state = get_or_create_state(if_else);
        state.set_incoming(in);
        ExposedType conditions = in;
        state.transfer(conditions);

        std::optional<ExposedType> merged;
        for (size_t i = 0; i < if_else.size(); ++i) {
            meet_into(merged, solve(if_else.at(i).first, conditions));
        }
        // Without a branch covering all cases, the input also flows through unchanged.
        if (!if_else.is_complete()) {
            meet_into(merged, conditions);
        }
        state.set_forward_exposed(*merged);
        return *merged;
    }

    ExposedType solve_loop(
        structured_control_flow::ControlFlowNode& loop, structured_control_flow::Sequence& body, const ExposedType& in
    ) {
        auto& state = get_or_create_state(loop);
        state.set_incoming(in);

        // Only shrinks, so it terminates: X ← X ∧ entry ∧ end of body ∧ continues.
        ExposedType header = in;
        LoopExits exits;
        while (true) {
            ExposedType body_in = header;
            state.transfer(body_in);
            loops_.emplace_back();
            ExposedType body_out = solve(body, body_in);
            exits = std::move(loops_.back());
            loops_.pop_back();

            ExposedType next = header;
            State::meet(next, body_out);
            if (exits.continues) {
                State::meet(next, *exits.continues);
            }
            if (State::equal(next, header)) {
                break;
            }
            header = std::move(next);
        }

        ExposedType out = header;
        state.transfer(out);
        if (exits.breaks) {
            State::meet(out, *exits.breaks);
        }
        state.set_forward_exposed(out);
        return out;
    }

    void finalize(structured_control_flow::ControlFlowNode& node) {
        if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            for (size_t i = 0; i < seq->size(); ++i) {
                finalize(seq->at(i));
            }
        } else if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(&node)) {
            for (size_t i = 0; i < if_else->size(); ++i) {
                finalize(if_else->at(i).first);
            }
        } else if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            finalize(loop->root());
        } else if (auto* loop = dyn_cast<structured_control_flow::While*>(&node)) {
            finalize(loop->root());
        } else if (auto found = states_.find(&node); found != states_.end()) {
            found->second->finalize();
        }
    }
};

/// Per-node state of a backward analysis: the sets at the node's exit and entry, as of the last solve.
template<typename T>
struct BackwardDataFlowState {
    using ExposedType = T;

    virtual ~BackwardDataFlowState() = default;

    /// The set leaving the node: what its successors expose.
    T outgoing;
    /// The set at the node's entry.
    T backward_exposed;

    /// Applies the node's own gens and kills to @p exposed, from its exit to its entry: a leaf's effect, or the uses
    /// in a loop header or branch condition.
    virtual void transfer(T& exposed) const = 0;
};

/**
 * @brief Base class for backward may data-flow analyses over structured control flow, such as liveness.
 *
 * The analysis walks the structured CFG tree against program order and propagates sets of facts with the gen/kill
 * framework:
 *
 *     in(n) = gen(n) ∪ (out(n) − kill(n))
 *
 * Facts hold on some path: joins (before branches, at loop headers) unite the sets of the successors
 * (`State::join`). A loop header unites the set after the loop with the one at the start of its body, which the end
 * of the body and each continue reach again; it is iterated to a fixed point. A break sees the set after its loop, a
 * return the boundary. Return, break and continue also see their successors in the sequence, which only adds facts
 * and stays sound.
 *
 * **Usage:**
 *
 * 1. Derive per-node State from BackwardDataFlowState<T>, implementing the static functions empty_in(),
 *    join(into, other) and equal(a, b).
 * 2. Derive from `BackwardStructuredDataFlowAnalysis<YourStateType>` and implement create_initial_state(node).
 * 3. Optionally override `boundary` to provide the set at the function's exit.
 * 4. Call `run_backward(root_sequence)`. Afterwards query `state(node)` for any visited node.
 */
template<typename State>
class BackwardStructuredDataFlowAnalysis {
public:
    virtual ~BackwardStructuredDataFlowAnalysis() = default;

    using ExposedType = typename State::ExposedType;

    /// Runs the analysis to a fixed point from the exit of @p root, typically `sdfg.root()`.
    void run_backward(structured_control_flow::Sequence& root) {
        exit_ = boundary();
        solve(root, exit_);
    }

    const State& state(const structured_control_flow::ControlFlowNode& node) const {
        return *states_.at(&node);
    }

    bool has_state(const structured_control_flow::ControlFlowNode& node) const {
        return states_.contains(&node);
    }

protected:
    State& get_or_create_state(const structured_control_flow::ControlFlowNode& node) {
        auto& ptr = states_[&node];
        if (!ptr) {
            ptr = create_initial_state(node);
        }
        return *ptr;
    }

    virtual std::unique_ptr<State> create_initial_state(const structured_control_flow::ControlFlowNode& node) = 0;

    /// The set at the function's exit. Default: empty set.
    virtual ExposedType boundary() {
        return State::empty_in();
    }

private:
    /// The sets a continue and a break of the innermost loop see: at its header and after it.
    struct LoopExits {
        ExposedType header;
        ExposedType after;
    };

    std::unordered_map<const structured_control_flow::ControlFlowNode*, std::unique_ptr<State>> states_;
    std::vector<LoopExits> loops_;
    ExposedType exit_;

    ExposedType solve(structured_control_flow::ControlFlowNode& node, const ExposedType& out) {
        if (auto* seq = dyn_cast<structured_control_flow::Sequence*>(&node)) {
            return solve(*seq, out);
        }
        if (auto* if_else = dyn_cast<structured_control_flow::IfElse*>(&node)) {
            return solve(*if_else, out);
        }
        if (auto* loop = dyn_cast<structured_control_flow::StructuredLoop*>(&node)) {
            return solve_loop(*loop, loop->root(), out);
        }
        if (auto* loop = dyn_cast<structured_control_flow::While*>(&node)) {
            return solve_loop(*loop, loop->root(), out);
        }

        ExposedType after = out;
        if (dyn_cast<structured_control_flow::Return*>(&node)) {
            State::join(after, exit_);
        } else if (dyn_cast<structured_control_flow::Break*>(&node) && !loops_.empty()) {
            State::join(after, loops_.back().after);
        } else if (dyn_cast<structured_control_flow::Continue*>(&node) && !loops_.empty()) {
            State::join(after, loops_.back().header);
        }
        auto& state = get_or_create_state(node);
        state.outgoing = after;
        state.transfer(after);
        state.backward_exposed = after;
        return after;
    }

    ExposedType solve(structured_control_flow::Sequence& seq, const ExposedType& out) {
        auto& state = get_or_create_state(seq);
        state.outgoing = out;
        ExposedType current = out;
        for (size_t i = seq.size(); i-- > 0;) {
            current = solve(seq.at(i), current);
        }
        state.backward_exposed = current;
        return current;
    }

    ExposedType solve(structured_control_flow::IfElse& if_else, const ExposedType& out) {
        auto& state = get_or_create_state(if_else);
        state.outgoing = out;
        // Without a branch covering all cases, the set after it also reaches the conditions.
        ExposedType merged = if_else.is_complete() ? State::empty_in() : out;
        for (size_t i = 0; i < if_else.size(); ++i) {
            State::join(merged, solve(if_else.at(i).first, out));
        }
        state.transfer(merged);
        state.backward_exposed = merged;
        return merged;
    }

    ExposedType solve_loop(
        structured_control_flow::ControlFlowNode& loop, structured_control_flow::Sequence& body, const ExposedType& out
    ) {
        auto& state = get_or_create_state(loop);
        state.outgoing = out;

        // Only grows, so it terminates: the header leads after the loop or into the body, whose end and continues
        // lead back to the header.
        ExposedType header = out;
        state.transfer(header);
        while (true) {
            loops_.push_back({header, out});
            ExposedType body_in = solve(body, header);
            loops_.pop_back();

            ExposedType next = out;
            State::join(next, body_in);
            state.transfer(next);
            State::join(next, header);
            if (State::equal(next, header)) {
                break;
            }
            header = std::move(next);
        }
        state.backward_exposed = header;
        return header;
    }
};

} // namespace analysis
} // namespace sdfg
