#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "sdfg/data_flow/library_node.h"
#include "sdfg/fp_math/contractions/kernel_builder.h"
#include "sdfg/passes/expansion/lib_node_expander.h"

namespace sdfg {
namespace fp_math {
namespace detail {

/// Largest K whose int8 products, each at most @p magnitude^2, sum exactly in Int32.
int64_t exact_int32_reduction(int64_t magnitude);

/// Whether @p node is a contraction these transformations handle at all: a MatMul or a GEMM node.
bool is_contraction(const data_flow::LibraryNode& node);

/// Why @p node cannot be computed by a low-precision contraction with a reduction of at most @p max_k; empty if it can.
/// A MatMul may repeat over batch dimensions only if @p batched.
std::string unsupported_contraction(const data_flow::LibraryNode& node, int64_t max_k, bool batched = false);

/// K of a contraction, null if @p node is none.
symbolic::Expression contraction_k(const data_flow::LibraryNode& node);

/// K of a supported contraction.
int64_t constant_k(const data_flow::LibraryNode& node);

/// The type the emulation of a contraction of @p type computes in: Double for Double, else Float, which holds every
/// value of the narrower floats exactly.
types::PrimitiveType compute_type(types::PrimitiveType type);

/// The element type of a contraction: its result's.
types::PrimitiveType contraction_type(const data_flow::LibraryNode& node);

/// The smallest positive normal value of @p type, or @p min_normal if larger: the smallest normal of the float a target
/// computes in, if it computes in a narrower one, below which values flush to zero.
double smallest_normal(types::PrimitiveType type, double min_normal = 0);

/// The matrices a batched contraction repeats over: its batch dimensions, outermost first; none for one matrix.
struct Batch {
    symbolic::MultiExpression extents;

    /// The number of matrices.
    symbolic::Expression count() const;
    /// The position of the matrix at @p entry, its index over the batch dimensions, in row-major order.
    symbolic::Expression position(const symbolic::MultiExpression& entry) const;
    /// Maps over the batch dimensions in @p scope, outermost first: the innermost body and the entry it is at.
    std::pair<structured_control_flow::Sequence*, symbolic::MultiExpression>
    maps(KernelBuilder& kb, structured_control_flow::Sequence& scope) const;
};

/// Reads A and B and writes the result of a contraction under expansion, as matrices indexed [row, column] of the
/// batch entry `entry` (none for one matrix).
class ContractionOperands {
public:
    virtual ~ContractionOperands() = default;

    symbolic::Expression m, n, k;
    types::PrimitiveType element;
    /// Whether A (m x k) or B (k x n) is stored transposed, its rows along its columns' elements.
    bool a_transposed = false, b_transposed = false;
    Batch batch;

    virtual KernelValue
    a(BlockBuilder& block,
      const symbolic::MultiExpression& entry,
      const symbolic::Expression& row,
      const symbolic::Expression& column) = 0;
    virtual KernelValue
    b(BlockBuilder& block,
      const symbolic::MultiExpression& entry,
      const symbolic::Expression& row,
      const symbolic::Expression& column) = 0;

    /// Stores the product @p value of A and B at [row, column], e.g. as `alpha value + beta C` for a GEMM, computed in
    /// the type of @p value.
    virtual void store(
        BlockBuilder& block,
        const KernelValue& value,
        const symbolic::MultiExpression& entry,
        const symbolic::Expression& row,
        const symbolic::Expression& column
    ) = 0;
};

/// X(o, i) of the batch entry `entry` of a matrix.
using MatrixRead = std::function<
    KernelValue(BlockBuilder&, const symbolic::MultiExpression&, const symbolic::Expression&, const symbolic::Expression&)>;

/// `S[o] = max(max_i |X(o, i)|, tiny)` in @p type over @p outer x @p inner, where @p read gives X(o, i), as a map over
/// o around a Max reduction over i; per matrix of @p batch, the results of each after those of the one before. Into
/// the container @p into if given, else a new buffer.
std::string absmax(
    KernelBuilder& kb,
    const std::string& prefix,
    const MatrixRead& read,
    const symbolic::Expression& outer,
    const symbolic::Expression& inner,
    double tiny,
    types::PrimitiveType type,
    const Batch& batch = {},
    const std::string& into = ""
);

/// Powers of two around the magnitudes @p magnitudes, in @p type: the exponents `E[o] = floor(log2(magnitudes[o])) +
/// 1`, so that `|x| < 2^E[o]` for every |x| <= magnitudes[o], and the inverse powers `I[o] = 2^-E[o]`. Results are
/// rescaled through the exponents, as scale_by_power_of_two(), since 2^E[o] itself may overflow. @p count magnitudes
/// per matrix of @p batch.
std::pair<std::string, std::string> power_of_two_scales(
    KernelBuilder& kb,
    const std::string& prefix,
    const std::string& magnitudes,
    const symbolic::Expression& count,
    types::PrimitiveType type,
    const Batch& batch = {}
);

/// `value * 2^exponent` in @p type, finite whenever the result is representable.
KernelValue scale_by_power_of_two(
    BlockBuilder& block, const KernelValue& value, const KernelValue& exponent, types::PrimitiveType type
);

/// The representative of @p value modulo the odd @p modulus in [-(modulus-1)/2, (modulus-1)/2], computed in @p type.
KernelValue symmetric_mod(BlockBuilder& block, const KernelValue& value, int64_t modulus, types::PrimitiveType type);

/// `P = A @ B` for the Int8 buffers A[m, k] and B[k, n] into the row-major Int32 buffer P[m, n], as a MatMul node. A
/// or B is stored transposed if @p a_transposed or @p b_transposed. Per matrix of @p batch, each buffer holds one
/// matrix after the other.
void int8_matmul(
    KernelBuilder& kb,
    const std::string& a,
    const std::string& b,
    const std::string& p,
    const symbolic::Expression& m,
    const symbolic::Expression& n,
    const symbolic::Expression& k,
    bool a_transposed = false,
    bool b_transposed = false,
    const Batch& batch = {}
);

/// Slicing with direct rescaling (see OzakiContraction) of A only: B's slices and the scales of its columns were
/// prepared before, as slicing with direct rescaling computes them, each slice an Int8 buffer holding the row-major
/// k x n matrix (one after the other per matrix of a batch), the scales a buffer of n per matrix in A's type. A takes
/// @p a_slices slices, as many as B if 0. A's scales are at least @p min_normal (see smallest_normal).
void build_slicing_direct_prepared(
    KernelBuilder& kb,
    ContractionOperands& operands,
    const std::vector<std::string>& b_slices,
    const std::string& scales_b,
    int a_slices = 0,
    double min_normal = 0
);

/// The scales of the rows of the @p rows x @p columns matrices X, their absolute maxima, into the container @p scales
/// and X's row-major Int8 slices into @p slices, as slicing with direct rescaling slices A (see OzakiContraction);
/// per matrix of @p batch, one after the other. @p read gives X(row, column) in @p type. The scales are at least
/// @p min_normal (see smallest_normal).
void build_row_slices(
    KernelBuilder& kb,
    const Batch& batch,
    types::PrimitiveType type,
    const symbolic::Expression& rows,
    const symbolic::Expression& columns,
    const MatrixRead& read,
    const std::string& scales,
    const std::vector<std::string>& slices,
    double min_normal = 0
);

/// The MatMul or GEMM node a transformation description refers to as its subgraph node "0".
data_flow::LibraryNode& contraction_from_json(builder::StructuredSDFGBuilder& builder, const nlohmann::json& j);

/// Runs @p build as the expansion of the contraction @p node, replacing it with the sequence it builds.
/// @param analysis_manager The analysis manager of @p builder's SDFG, handed to the expansion
void expand_contraction(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    data_flow::LibraryNode& node,
    const std::function<void(KernelBuilder&, ContractionOperands&)>& build
);

} // namespace detail
} // namespace fp_math
} // namespace sdfg
