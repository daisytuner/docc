#pragma once

#include <optional>
#include <string>
#include <vector>

#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"

namespace sdfg {

namespace builder {
class StructuredSDFGBuilder;
}
namespace structured_control_flow {

/**
 * @brief Categories of schedule types for Map nodes
 * Defines the high-level classification of scheduling strategies.
 */
enum class ScheduleTypeCategory {
    Offloader = 0,
    Parallelizer = 1,
    // 2 was the removed Vectorizer category; values are serialized, so keep them stable.
    None = 3
};

/**
 * @brief Represents a schedule type for Map nodes
 *
 * ScheduleType encapsulates the execution schedule for Map loops, including
 * the scheduling strategy and associated properties. Different schedule types
 * control how loop iterations are distributed and executed.
 */
class ScheduleType {
private:
    std::unordered_map<std::string, std::string> properties_;
    std::string value_;
    ScheduleTypeCategory category_;

public:
    ScheduleType(std::string value, ScheduleTypeCategory category) : value_(value), category_(category) {
    }

    /**
     * @brief Get the schedule type identifier
     * @return Schedule type string (e.g., "SEQUENTIAL", "CPU_PARALLEL")
     */
    const std::string& value() const {
        return value_;
    }

    /**
     * @brief Get all schedule properties
     * @return Map of property names to values
     */
    const std::unordered_map<std::string, std::string>& properties() const {
        return properties_;
    }

    /**
     * @brief Get the schedule type category
     * @return Schedule type category enum
     */
    ScheduleTypeCategory category() const {
        return category_;
    }

    /**
     * @brief Set a schedule property
     * @param key Property name
     * @param value Property value
     */
    void set_property(const std::string& key, const std::string& value) {
        if (properties_.find(key) == properties_.end()) {
            properties_.insert({key, value});
            return;
        }
        properties_.at(key) = value;
    }

    /**
     * @brief Remove a schedule property if present
     * @param key Property name
     */
    void remove_property(const std::string& key) {
        properties_.erase(key);
    }

    void operator=(const ScheduleType& rhs) {
        value_ = rhs.value_;
        properties_.clear();
        for (const auto& entry : rhs.properties_) {
            properties_.insert(entry);
        }
        category_ = rhs.category_;
    }
};

/**
 * @brief Sequential schedule type for Map nodes
 *
 * Indicates that loop iterations execute sequentially in order.
 */
class ScheduleType_Sequential {
public:
    static const std::string value() {
        return "SEQUENTIAL";
    }
    static ScheduleType create() {
        return ScheduleType(value(), ScheduleTypeCategory::None);
    }
};

/**
 * @brief Unroll annotation carried as a generic property on any ScheduleType.
 *
 * Unrolling is orthogonal to the execution strategy (a loop stays SEQUENTIAL /
 * CUDA / ... ), so it is stored as a `"unroll"` property rather than a distinct
 * schedule kind. When set, the loop codegen emits `#pragma clang loop unroll(full)`.
 */
class ScheduleType_Unroll {
public:
    /// Mark (or clear) the schedule for full unrolling.
    static void set(ScheduleType& schedule, bool full = true) {
        schedule.set_property("unroll", full ? "full" : "none");
    }

    /// True if the schedule is marked for full unrolling.
    static bool is_set(const ScheduleType& schedule) {
        auto it = schedule.properties().find("unroll");
        return it != schedule.properties().end() && it->second == "full";
    }
};

/**
 * @brief Vectorization annotation carried as a generic property on any ScheduleType.
 *
 * Like unrolling, vectorization is orthogonal to the execution strategy, so it is stored
 * as a `"vectorize"` property rather than a distinct schedule kind. When set, the loop
 * codegen emits `#pragma clang loop vectorize(enable) interleave(enable)`.
 */
class ScheduleType_Vectorize {
public:
    static constexpr const char* KEY = "vectorize";

    /// Schedule value of the removed VECTORIZE schedule kind, still found in legacy serialized SDFGs.
    static constexpr const char* LEGACY_VALUE = "VECTORIZE";

    /// Mark (or clear) the schedule for vectorization.
    static void set(ScheduleType& schedule, bool enable = true) {
        schedule.set_property(KEY, enable ? "enable" : "disable");
    }

    /// True if the schedule is marked for vectorization.
    static bool is_set(const ScheduleType& schedule) {
        auto it = schedule.properties().find(KEY);
        return it != schedule.properties().end() && it->second == "enable";
    }
};

/**
 * @brief No-fusion annotation carried as a generic property on any ScheduleType.
 *
 * Stored as `"fusion" = "none"`. Loop/map fusion passes never fuse a loop carrying it,
 * e.g. to keep expanded GEMM/MatMul nests separate from their init loops and neighbours.
 */
class ScheduleType_NoFusion {
public:
    static void set(ScheduleType& schedule, bool no_fusion = true) {
        schedule.set_property("fusion", no_fusion ? "none" : "default");
    }

    static bool is_set(const ScheduleType& schedule) {
        auto it = schedule.properties().find("fusion");
        return it != schedule.properties().end() && it->second == "none";
    }
};

/**
 * @brief Zero-initialization annotation carried as a generic property on any ScheduleType.
 *
 * Stored as `"init" = "zero"` on the outermost loop of an initialization nest. The producer
 * (e.g. the naive MatMul/GEMM expansion) certifies that the nest only writes zeros to exactly
 * the output region of the matmul nest directly following it. Such a nest may be eliminated
 * once that matmul is lowered to MMA (see RedundantZeroInitElimination).
 */
class ScheduleType_ZeroInit {
public:
    static constexpr const char* KEY = "init";

    static void set(ScheduleType& schedule, bool zero_init = true) {
        schedule.set_property(KEY, zero_init ? "zero" : "none");
    }

    static bool is_set(const ScheduleType& schedule) {
        auto it = schedule.properties().find(KEY);
        return it != schedule.properties().end() && it->second == "zero";
    }
};

/**
 * @brief Annotations describing a whole loop nest rather than a single loop's execution strategy.
 *
 * They live on the outermost loop of a nest and must survive schedule changes (offloading,
 * parallelization, ...) of that loop, but must not be duplicated onto inner loops.
 */
class ScheduleType_NestAnnotations {
public:
    static const std::vector<std::string>& keys() {
        static const std::vector<std::string> keys{"fusion", ScheduleType_ZeroInit::KEY};
        return keys;
    }

    /// Copy all nest annotations present on @p from onto @p to (overwriting).
    static void copy(const ScheduleType& from, ScheduleType& to) {
        for (const auto& key : keys()) {
            auto it = from.properties().find(key);
            if (it != from.properties().end()) {
                to.set_property(key, it->second);
            }
        }
    }

    /// Copy nest annotations present on @p from onto @p to, unless @p to already sets them.
    static void inherit(const ScheduleType& from, ScheduleType& to) {
        for (const auto& key : keys()) {
            auto it = from.properties().find(key);
            if (it != from.properties().end() && !to.properties().contains(key)) {
                to.set_property(key, it->second);
            }
        }
    }

    /// Remove all nest annotations from @p schedule.
    static void strip(ScheduleType& schedule) {
        for (const auto& key : keys()) {
            schedule.remove_property(key);
        }
    }
};


/**
 * @brief Base class for structured loop constructs
 *
 * StructuredLoop is the abstract base class for all structured loop types in
 * a StructuredSDFG. It provides common functionality for loops with:
 * - An induction variable (loop counter)
 * - An initialization expression
 * - An update expression (how the induction variable changes each iteration)
 * - A loop condition (when to continue iterating)
 * - A body sequence containing the loop's control flow
 *
 * Derived loop types include:
 * - For: Traditional for-loops with explicit initialization, condition, and update
 * - Map: Parallel loops that can be mapped to parallel execution
 *
 * **Loop Structure:**
 * ```
 * indvar = init
 * while (condition):
 *   <body sequence>
 *   indvar = update
 * ```
 *
 * The loop body is a Sequence that can contain any control flow nodes (blocks,
 * nested loops, conditionals, etc.).
 *
 * @see For
 * @see Map
 * @see Sequence
 */
class StructuredLoop : public ControlFlowNode {
    friend class sdfg::builder::StructuredSDFGBuilder;

protected:
    symbolic::Symbol indvar_;
    symbolic::Expression init_;
    symbolic::Expression update_;
    symbolic::Condition condition_;

    std::unique_ptr<Sequence> root_;

    ScheduleType schedule_type_;

    // Memoized header analyses; every writer of indvar/init/update/condition must reset them.
    mutable std::optional<symbolic::Integer> stride_cache_;
    mutable std::optional<symbolic::Expression> canonical_bound_cache_;
    mutable std::optional<symbolic::Expression> num_iterations_cache_;

    void reset_cache();

    symbolic::Integer compute_stride() const;

    symbolic::Expression compute_canonical_bound() const;

    symbolic::Expression compute_num_iterations() const;

    StructuredLoop(
        size_t element_id,
        const DebugInfo& debug_info,
        ControlFlowNode* parent,
        symbolic::Symbol indvar,
        symbolic::Expression init,
        symbolic::Expression update,
        symbolic::Condition condition,
        const ScheduleType& schedule_type = ScheduleType_Sequential::create()
    );

    static constexpr size_t REQUIRED_ELEMENT_IDS = 2;

public:
    /// Bitmask of all concrete ElementTypes that are StructuredLoops.
    static constexpr ElementType TypeGroup = ElementType::For | ElementType::Map | ElementType::Reduce;

    /// LLVM-style RTTI predicate: true if \p element is a StructuredLoop.
    static bool classof(const Element& element) {
        return is_a(element.type_id(), TypeGroup);
    }

    virtual ~StructuredLoop() = default;

    StructuredLoop(const StructuredLoop& node) = delete;
    StructuredLoop& operator=(const StructuredLoop&) = delete;

    void validate(const Function& function) const override;

    /**
     * @brief Get the induction variable (loop counter) symbol
     * @return The loop's induction variable
     */
    const symbolic::Symbol indvar() const;

    /**
     * @brief Get the initialization expression for the induction variable
     * @return Expression evaluated to initialize the induction variable
     */
    const symbolic::Expression init() const;

    /**
     * @brief Get the update expression for the induction variable
     * @return Expression evaluated to update the induction variable each iteration
     */
    const symbolic::Expression update() const;

    /**
     * @brief Get the loop continuation condition
     * @return Boolean expression evaluated before each iteration; loop continues while true
     */
    const symbolic::Condition condition() const;

    /**
     * @brief Access the loop body sequence
     * @return Reference to the sequence containing the loop body
     */
    Sequence& root() const;

    /**
     * @brief Get the scheduling strategy for this Map
     * @return The schedule type (sequential, parallel, etc.)
     */
    const ScheduleType& schedule_type() const;

    /**
     * @brief Replace occurrences of an expression in loop parameters and body
     * @param old_expression Expression to replace
     * @param new_expression Expression to replace with
     */
    void replace(const symbolic::Expression old_expression, const symbolic::Expression new_expression) override;

    void replace(const symbolic::ExpressionMapping& replacements) override;

    /**
     * @brief Describes the stride of a loop's update as a constant.
     *
     * @return The stride of the loop's update as a constant, otherwise null.
     */
    symbolic::Integer stride() const;

    /**
     * @brief Checks if the loop has a positive unit stride (i.e., update is indvar + 1).
     *
     * @return True if the loop has a positive unit stride, false otherwise.
     */
    bool is_contiguous() const;

    /**
     * @brief Checks if the loop is monotonic (i.e., stride is a positive integer).
     *
     * @return True if the loop is monotonic, false otherwise.
     */
    bool is_monotonic() const;

    /**
     * @brief Describes the bound of a loop as a closed-form expression.
     *
     * Example: i <= N && i < M -> i < min(N + 1, M)
     *
     * The bound describes the whole condition along the loop's stride; returns
     * null if remaining conditions cannot be proved redundant.
     *
     * @return The bound of the loop as a closed-form expression, otherwise null.
     */
    symbolic::Expression canonical_bound() const;

    /**
     * @brief Describes the upper bound of a loop (for positive stride).
     *
     * Extracts the exclusive upper bound from conditions like:
     *   - i < N -> N
     *   - i <= N -> N + 1
     *   - i + offset < N -> N - offset
     *
     * This is a necessary bound, not necessarily an equivalent loop condition.
     * @return The upper bound expression, or null if not extractable.
     */
    symbolic::Expression canonical_bound_upper() const;

    /**
     * @brief Describes the lower bound of a loop (for negative stride).
     *
     * Extracts the exclusive lower bound from conditions like:
     *   - bound < i -> bound
     *   - bound <= i -> bound - 1
     *
     * This is a necessary bound, not necessarily an equivalent loop condition.
     * @return The lower bound expression, or null if not extractable.
     */
    symbolic::Expression canonical_bound_lower() const;

    /**
     * @brief Describes the number of iterations of a loop as a closed-form expression.
     *
     * @return The number of iterations of the loop as a closed-form expression, otherwise null.
     */
    symbolic::Expression num_iterations() const;

    /**
     * @brief Overapproximated (upper-bound) number of iterations.
     *
     * Same formula as @ref num_iterations, but applies @ref symbolic::overapproximate
     * to the numerator before dividing by the stride. This collapses tile-style
     * patterns where the canonical bound is a `min(...)` containing the loop's
     * init expression. For example, with `init = k_tile0` and condition
     * `k < k_tile0 + 8 && k < 500`, @ref num_iterations returns
     * `max(0, min(500 - k_tile0, 8))` while this helper returns the constant `8`.
     *
     * The returned expression is always >= @ref num_iterations for all symbol
     * valuations. Use this when a conservative integer upper bound is needed
     * (e.g. tile sizing, working-set estimates) and the exact symbolic form is
     * not required.
     *
     * @return An expression that upper-bounds the iteration count, otherwise null.
     */
    symbolic::Expression num_iterations_approx() const;

    /**
     * @brief Checks if the loop is in a normal form.
     *
     * Criteria:
     *      - Loop starts from zero
     *      - Loop has positive unit stride (i + 1)
     *      - Loop has canonical bound
     */
    bool is_loop_normal_form() const;
};

} // namespace structured_control_flow
} // namespace sdfg
