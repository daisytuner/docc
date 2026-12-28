#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/data_flow_node.h>
#include <sdfg/data_flow/memlet.h>
#include <sdfg/data_flow/tasklet.h>
#include <sdfg/einsum/einsum_node.h>
#include <sdfg/memory/layout.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/symbolic/conjunctive_normal_form.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/visitor/structured_sdfg_visitor.h>

namespace sdfg::einsum {

/**
 * @brief A single einsum dimension's contribution to one operand's access subset.
 *
 * The dimension's induction variable appears in exactly one index position of the operand's
 * subset, scaled by an integer factor to support linearized accesses (e.g. `i` in `[k + i*8]`
 * contributes to index position 0 with factor 8).
 */
struct EinsumIndexContribution {
    /// Induction variable of the contributing dimension.
    symbolic::Symbol indvar;
    /// Index position within the original subset that this dimension contributes to.
    size_t index = 0;
    /// Integer coefficient of the indvar within that index expression.
    int64_t factor = 1;

    symbolic::Expression factor_expr() const;
};

/**
 * @brief How the consumed einsum dimensions map onto one operand's access subset.
 *
 * Records, per operand, which dimensions contribute to which original index position (and with
 * which factor), plus how many of the original subset's index positions - counted from the
 * innermost outward - are fully reconstructed by those contributions. The outermost
 * `subset.size() - covered` positions are outer/irrelevant to the einsum operation.
 */
struct EinsumIndexing {
    /// Contributions of individual dimensions to this operand's index positions.
    std::vector<EinsumIndexContribution> contributions;
    /// Number of innermost original index positions fully covered by the dimensions.
    size_t covered = 0;
};

/**
 * @brief An operand's access as a linear function of the cluster's dimensions.
 *
 * The element accessed is `offset + sum_d strides[d] * (dims[d].indvar - dims[d].init)`, in elements of the operand's
 * base type: `offset` is the element of the first iteration, and `strides[d]` is zero for dimensions the operand does
 * not use.
 */
struct LinearAccess {
    symbolic::Expression offset;
    std::vector<symbolic::Expression> strides;

    bool uses(size_t dim) const;
};

/**
 * @brief A single consumed dimension's contribution to one operand, found during promotion.
 *
 * `contributes` is false when the dimension's indvar does not appear in the operand's subset.
 */
struct OperandContribution {
    bool contributes = false;
    /// Index position within the operand's subset it contributes to.
    size_t index = 0;
    /// Integer coefficient of the indvar in that index expression.
    int64_t factor = 1;
};

/**
 * @brief Result of checking whether a loop can be folded into a cluster.
 *
 * Lists the new dimension's contribution to the output and to every input operand. `ok` is false
 * when the indvar violates the integer-affine index pattern in some operand, or contributes to no
 * operand at all.
 */
struct PromotionCheck {
    bool ok = false;
    OperandContribution output;
    std::vector<OperandContribution> inputs;
};

class EinsumEdge {
public:
    virtual ~EinsumEdge() = default;

    /// The subset the edge accesses its container at, in its base type.
    virtual const data_flow::Subset& subset() const = 0;
    virtual const types::IType& base_type() const = 0;
    virtual data_flow::Memlet* original_edge() const = 0;

    /// The indices detection reasons with: the subset, or its delinearization into layout() if there is one.
    virtual const data_flow::Subset& indices() const {
        return subset();
    }
    /// The layout indices() address the container through, if they are delinearized.
    virtual const math::tensor::TensorLayout* layout() const {
        return nullptr;
    }
};

class EinsumEdgeOriginal : public EinsumEdge {
    data_flow::Memlet* edge;
    /// The access LayoutAnalysis delinearized the memlet into, if any.
    std::optional<std::pair<data_flow::Subset, math::tensor::TensorLayout>> delinearized_;

public:
    EinsumEdgeOriginal(data_flow::Memlet* edge) : edge(edge) {
    }

    void delinearize(const data_flow::Subset& indices, const math::tensor::TensorLayout& layout) {
        delinearized_.emplace(indices, layout);
    }
    const data_flow::Subset& indices() const override {
        return delinearized_ ? delinearized_->first : edge->subset();
    }
    const math::tensor::TensorLayout* layout() const override {
        return delinearized_ ? &delinearized_->second : nullptr;
    }

    const data_flow::Subset& subset() const override {
        return edge->subset();
    }
    const types::IType& base_type() const override {
        return edge->base_type();
    }
    data_flow::Memlet* original_edge() const override {
        return edge;
    }
};

class EinsumEdgeVirtual : public EinsumEdge {
    data_flow::Subset subset_;
    const data_flow::Memlet* edge;

public:
    EinsumEdgeVirtual(const data_flow::Memlet* edge, const data_flow::Subset& subset) : subset_(subset), edge(edge) {
    }

    const data_flow::Subset& subset() const override {
        return subset_;
    }
    const types::IType& base_type() const override {
        return edge->base_type();
    }
    data_flow::Memlet* original_edge() const override {
        return nullptr;
    }
};

/**
 * @brief Non-destructive counterpart of an EinsumNode.
 *
 * Carries the same properties as an EinsumNode (dims, out/in indices, inputs)
 * but instead of being materialized in the graph it only references the graph
 * elements it represents. Additionally it records which dataflow nodes and which
 * surrounding loops have been consumed (folded) into the cluster.
 */
class EinsumCluster {
public:
    /// Block that holds the reduction core of this cluster.
    structured_control_flow::Block* block = nullptr;

    // Core einsum properties (mirroring EinsumNode, but excluding the implicit
    // "__einsum_out" reduction input, which is represented by output_node/out_indices).
    std::vector<EinsumDimension> dims;
    std::vector<std::unique_ptr<EinsumEdge>> in_edges;
    std::vector<std::string> inputs;

    /// Inner-index mapping per input operand (parallel to in_indices/inputs).
    std::vector<EinsumIndexing> einsum_in_indices;
    /// Inner-index mapping of the output operand.
    EinsumIndexing einsum_out_indices;

    /// Reduction/output access node of the cluster.
    std::unique_ptr<EinsumEdge> output_edge = nullptr;
    data_flow::AccessNode* output_node = nullptr;
    /// Source node for each input connector (may be null for synthetic constants).
    std::unordered_map<std::string, data_flow::DataFlowNode*> input_nodes;
    /// True if the core reduction was a subtraction (carries an implicit -1 factor).
    bool subtraction = false;
    /// The type the operands are converted to before they are multiplied, if a conversion widening them exactly was
    /// folded in, as an Int8 x Int8 contraction computes in Int32; Void if they are multiplied as they are read.
    types::PrimitiveType compute_type = types::PrimitiveType::Void;

    /// Dataflow nodes folded into this cluster (reduction tasklet, mul tasklets, ...).
    std::list<data_flow::DataFlowNode*> consumed_nodes;
    /// Surrounding loops folded into this cluster as reduction/free dimensions. From outermost to innermost
    std::list<structured_control_flow::StructuredLoop*> consumed_loops;

    std::pair<data_flow::AccessNode*, const data_flow::Subset&> get_input_for(size_t input_idx);

    const std::vector<EinsumIndexing>& get_input_indexings() const;

    std::string toStr() const;

    const data_flow::Subset& get_input_subset(size_t input_idx) const;

    const EinsumIndexing& get_output_indexing() const;

    /// The linear access of input @p input_idx, or of the output for -1; nullopt if its element is no linear function
    /// of the dims or its base type has no element layout.
    std::optional<LinearAccess> linear_access(int input_idx) const;

    const data_flow::Subset& out_indices() const;

    /// The indices detection reasons with of the output: out_indices(), or their delinearization (EinsumEdge::indices).
    const data_flow::Subset& output_indices() const;
};

/**
 * @brief Non-destructive detection of einsum clusters in a StructuredSDFG.
 *
 * Traverses the graph from a user-chosen starting point, builds the loop stack
 * and tries to represent each Block of dataflow with a single EinsumCluster. If
 * a loop scope only contains a single EinsumCluster and no other operation, the
 * loop is folded into that cluster on the way out of the scope.
 *
 * Accesses are read as LayoutAnalysis delinearizes them (EinsumEdge::indices), so loops striding through flat
 * memory by a symbol fold in like any other.
 *
 * The SDFG is never modified.
 */
class EinsumDetection : public visitor::ActualStructuredSDFGVisitor {
protected:
    struct BlockState {
        std::unordered_set<data_flow::DataFlowNode*> consumed_nodes;
        std::list<EinsumCluster*> clusters;
    };
    struct LoopScopeState {
        /// found more than a single block in this scope, or sth. else that makes it impossible to consume the
        /// surrounding loop into the singular einsum cluster that represents its contents.
        bool non_reducible = false;
        EinsumCluster* representing_last_block_ = nullptr;
    };


    /// all that have been found
    std::vector<std::unique_ptr<EinsumCluster>> all_einsums_;
    /// those that are relevant to the current scope.
    std::vector<LoopScopeState> loop_stack_;

    static bool subsets_eq(const data_flow::Subset& subset1, const data_flow::Subset& subset2);

    EinsumCluster& new_cluster(structured_control_flow::Block& block);

    /// Try to lift a reduction tasklet into a fresh einsum cluster core.
    EinsumCluster* try_lift(structured_control_flow::Block& block, data_flow::Tasklet& tasklet);

    /// Mirror an already existing EinsumNode into a cluster.
    EinsumCluster* from_einsum_node(structured_control_flow::Block& block, EinsumNode& einsum_node);

    /// Try to fold a multiplication feeding an input into the cluster. Returns true if applied.
    static bool try_extend(BlockState& state, EinsumCluster& cluster);

    static bool subset_contains_symbol(const data_flow::Subset& subset, const symbolic::Symbol& symbol);

    /// Verify the loop can be folded and return the new dimension's per-operand contributions.
    PromotionCheck can_promote(EinsumCluster& cluster, structured_control_flow::StructuredLoop& loop);
    void apply_promote(EinsumCluster& cluster, structured_control_flow::StructuredLoop& loop, const PromotionCheck& check);

    /// Recompute the per-operand inner-index mappings from the current dims and subsets.
    void recompute_einsum_indices(EinsumCluster& cluster);

    bool block_fully_consumed(BlockState& state, structured_control_flow::Block& block);
    void register_cluster_in_scope(EinsumCluster* cluster);

    analysis::AnalysisManager& analysis_manager_;
    /// Delinearizes accesses, so that loops striding by symbols fold in, as over `a[i * N + j]`; set by run().
    memory::LayoutAnalysis* layouts_ = nullptr;

    /// Delinearizes the edges of the clusters of @p state.
    void delinearize(BlockState& state);

public:
    /// Detection reading accesses as @p analysis_manager's LayoutAnalysis delinearizes them.
    explicit EinsumDetection(analysis::AnalysisManager& analysis_manager);

    /// Exclusive upper bound of @p indvar in a loop condition, or null if the condition has none.
    static symbolic::Expression cnf_to_upper_bound(const symbolic::CNF& cnf, const symbolic::Symbol indvar);

    /// Loop for operations (reductions) that can form the core of einsum clusters.
    void find_einsum_core_ops(BlockState& state, structured_control_flow::Block& block);

    /// for all the clusters of the block last scanned into BlockState, try to consume all the input operations that
    /// feed into them and are still unconsumed, and add them to the clusters.
    void consume_input_operations(BlockState& state);

    /**
     * If there is a cluster representing the full contents of the loop, try to have it consume this loop
     * @param state
     * @param loop
     * @return true if the loop was successfully consumed by the cluster, false otherwise.
     */
    bool try_to_consume_loop(EinsumCluster& einsum, structured_control_flow::StructuredLoop& loop);

    void filter_for_coverage();

    /// Run detection starting from the given control flow node.
    size_t run(structured_control_flow::ControlFlowNode& start);

    /// All einsum clusters found during the last run.
    const std::vector<std::unique_ptr<EinsumCluster>>& einsums() const {
        return all_einsums_;
    }

    using visitor::ActualStructuredSDFGVisitor::visit;

    bool visit(structured_control_flow::Block& node) override;
    bool visit(structured_control_flow::AssignmentBlock& node) override;
    bool visit(structured_control_flow::IfElse& node) override;
    bool visit(structured_control_flow::While& node) override;
    bool visit(structured_control_flow::Return& node) override;
    bool handleStructuredLoop(structured_control_flow::StructuredLoop& loop) override;
};

/**
 * @brief The loop nest that zeroes exactly the elements @p cluster accumulates into, right before it.
 *
 * The cluster's loops compute `Y += ...`; with such a fill in front, they compute `Y = ...`. A match is the sibling
 * directly before the cluster's outermost consumed loop: a perfect nest of unit-stride loops around a single
 * `constant 0 -> assign -> Y` block, whose loops iterate the cluster's output dimensions and whose store hits the
 * cluster's output element. The output must not be one of the cluster's inputs.
 *
 * @return the outermost loop of the fill, or nullptr if there is none
 */
structured_control_flow::StructuredLoop* find_output_zero_fill(const EinsumCluster& cluster);

} // namespace sdfg::einsum
