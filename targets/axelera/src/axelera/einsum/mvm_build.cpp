#include "docc/target/axelera/einsum/mvm_build.h"

#include <algorithm>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/deepcopy/structured_sdfg_deep_copy.h>
#include <sdfg/structured_control_flow/if_else.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/while.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include "docc/target/axelera/library_nodes/imc_load_node.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::einsum {

using namespace sdfg;

namespace {

/**
 * Builds the MVM computation of an Int8 matmul with B_q row-major into a sequence: each AI core of the grid multiplies
 * its block of the rows of A_q with its block of the columns of B_q, row by row, into float32 products.
 */
class MvmBuilder {
    sdfg::passes::LibNodeExpander::AccessNodeExpand& access_;
    builder::StructuredSDFGBuilder& builder_;
    structured_control_flow::Sequence& sequence_;
    const analysis::MvmProblem& problem_;
    DebugInfo debug_info_;
    MvmOperands operands_;
    /// The IMC array B is loaded into in a core's program.
    std::string weights_;
    types::Scalar f32_{types::PrimitiveType::Float};
    types::Scalar i8_{types::PrimitiveType::Int8};
    types::Scalar i64_{types::PrimitiveType::Int64};

    std::string container(const std::string& prefix, const types::IType& type) {
        auto name = builder_.find_new_name(prefix);
        builder_.add_container(name, type);
        return name;
    }

    symbolic::Symbol loop_variable(const std::string& prefix) {
        return symbolic::symbol(container(prefix, i64_));
    }

    /// What every panel of a core's columns shares: the core, and the matrix of a batch.
    struct CoreMatrix {
        symbolic::Expression core;
        symbolic::Expression matrix;
    };

    /// The MVMs of @p width columns of each core's block, from @p column of the block on, into @p scope: in panels of
    /// the reduction, each of the core's rows of A after the other; their loop.
    MvmRowLoop panel(
        structured_control_flow::Sequence& scope, const CoreMatrix& at, const symbolic::Expression& column, int64_t width
    ) {
        auto* inner = &scope;
        symbolic::Expression first = symbolic::zero();
        symbolic::Condition accumulate = operands_.accumulate ? symbolic::__true__() : symbolic::__false__();
        auto panels = problem_.k / problem_.k_panel;
        if (panels > 1) {
            auto panel = loop_variable("mvm_panel");
            auto& loop = builder_.add_for(
                *inner,
                panel,
                symbolic::Lt(panel, symbolic::integer(panels)),
                symbolic::zero(),
                symbolic::add(panel, symbolic::one()),
                debug_info_
            );
            inner = &loop.root();
            first = symbolic::mul(panel, symbolic::integer(problem_.k_panel));
            accumulate = operands_.accumulate ? accumulate : symbolic::Lt(symbolic::zero(), panel);
        }
        if (operands_.in_program) {
            load_weights(*inner, first, column, width);
        }
        return rows_of(*inner, at, column, width, first, accumulate, problem_.m / problem_.row_cores);
    }

    /// The MVMs of a panel (see panel) into @p scope.
    MvmRowLoop rows_of(
        structured_control_flow::Sequence& scope,
        const CoreMatrix& at,
        const symbolic::Expression& column,
        int64_t width,
        const symbolic::Expression& first,
        const symbolic::Condition& accumulate,
        int64_t rows_per_core
    ) {
        auto row = loop_variable("mvm_row");
        auto& rows = builder_.add_for(
            scope,
            row,
            symbolic::Lt(row, symbolic::integer(rows_per_core)),
            symbolic::zero(),
            symbolic::add(row, symbolic::one()),
            debug_info_
        );
        auto& block = builder_.add_block(rows.root(), {}, debug_info_);
        auto one = symbolic::one();
        auto n = symbolic::integer(problem_.n);
        auto k = symbolic::integer(problem_.k);
        auto k_panel = symbolic::integer(problem_.k_panel);
        // The cores of a row of the grid share their rows of A, those of a column their columns of B.
        symbolic::Expression row_block = at.core;
        symbolic::Expression column_block = at.core;
        if (problem_.row_cores > 1 && problem_.column_cores > 1) {
            row_block = symbolic::div(at.core, symbolic::integer(problem_.column_cores));
            column_block = symbolic::mod(at.core, symbolic::integer(problem_.column_cores));
        }
        symbolic::Expression i = row;
        symbolic::Expression j = column;
        if (problem_.row_cores > 1) {
            i = symbolic::add(symbolic::mul(row_block, symbolic::integer(rows_per_core)), row);
        }
        if (problem_.column_cores > 1) {
            j = symbolic::add(symbolic::mul(column_block, symbolic::integer(problem_.core_columns())), column);
        }
        auto columns = symbolic::integer(width);
        auto in_matrix = [&](int64_t elements, const symbolic::Expression& offset) {
            return symbolic::add(symbolic::mul(at.matrix, symbolic::integer(elements)), offset);
        };
        math::tensor::TensorLayout layout_a(
            {one, k_panel},
            {k, one},
            symbolic::add(operands_.a_offset, in_matrix(problem_.m * problem_.k, symbolic::add(symbolic::mul(i, k), first)))
        );
        math::tensor::TensorLayout layout_b(
            {k_panel, columns},
            {n, one},
            symbolic::add(operands_.b_offset, in_matrix(problem_.k * problem_.n, symbolic::add(symbolic::mul(first, n), j)))
        );
        math::tensor::TensorLayout layout_y(
            {one, columns},
            {n, one},
            symbolic::add(operands_.y_offset, in_matrix(problem_.m * problem_.n, symbolic::add(symbolic::mul(i, n), j)))
        );
        auto& node = static_cast<math::tensor::MatMulNode&>(builder_.add_library_node<math::tensor::MatMulNode>(
            block,
            debug_info_,
            layout_a,
            layout_b,
            math::tensor::ContractionTypes{
                types::PrimitiveType::Int8, types::PrimitiveType::Int32, types::PrimitiveType::Float
            },
            &layout_y,
            ImplementationType_Axelera
        ));
        node.set_accumulate(accumulate);
        types::Pointer i8_pointer(i8_);
        types::Pointer f32_pointer(f32_);
        // The matmul's inputs are Y, A and B.
        builder_.add_computational_memlet(
            block, access_.add_scalar_input_access(block, operands_.y), node, "Y", {}, f32_pointer, debug_info_
        );
        builder_.add_computational_memlet(
            block, access_.add_scalar_input_access(block, operands_.a), node, "A", {}, i8_pointer, debug_info_
        );
        auto& weights = weights_.empty() ? access_.add_scalar_input_access(block, operands_.b)
                                         : builder_.add_access(block, weights_, debug_info_);
        builder_.add_computational_memlet(block, weights, node, "B", {}, i8_pointer, debug_info_);
        return {&rows, i, j, width};
    }

    /// `T[i, j] = A[i, :] @ B[:, j]` on the MVM, each AI core of the grid multiplying its block of rows of A with its
    /// block of B's columns: in panels of those columns, loaded into the IMC one after the other, the last one narrower
    /// if they do not divide evenly, and each in panels of the reduction.
    std::vector<MvmRowLoop> multiply() {
        symbolic::Expression core = symbolic::zero();
        auto* scope = &sequence_;
        if (!operands_.in_program) {
            auto counter = loop_variable("mvm_core");
            auto& cores = builder_.add_map(
                sequence_,
                counter,
                symbolic::Lt(counter, symbolic::integer(problem_.cores())),
                symbolic::zero(),
                symbolic::add(counter, symbolic::one()),
                ScheduleType_Axelera::create(Level::Core, problem_.cores()),
                debug_info_
            );
            scope = &cores.root();
            core = counter;
        }
        // A batch runs its matrices one after the other on every core of a grid, each grid its block of them.
        auto grid = problem_.row_cores * problem_.column_cores;
        auto matrices = problem_.batch / problem_.batch_cores;
        symbolic::Expression grid_core = core;
        symbolic::Expression matrix = symbolic::zero();
        if (problem_.batch_cores > 1) {
            matrix = symbolic::mul(symbolic::div(core, symbolic::integer(grid)), symbolic::integer(matrices));
            if (grid > 1) {
                grid_core = symbolic::mod(core, symbolic::integer(grid));
            }
        }
        if (matrices > 1) {
            auto counter = loop_variable("mvm_matrix");
            auto& loop = builder_.add_for(
                *scope,
                counter,
                symbolic::Lt(counter, symbolic::integer(matrices)),
                symbolic::zero(),
                symbolic::add(counter, symbolic::one()),
                debug_info_
            );
            scope = &loop.root();
            matrix = symbolic::add(matrix, counter);
        }
        CoreMatrix at{grid_core, matrix};
        auto width = problem_.panel_columns();
        auto full = problem_.core_columns() / width;
        auto tail = problem_.core_columns() % width;
        std::vector<MvmRowLoop> loops;
        if (full > 1) {
            auto counter = loop_variable("mvm_column_panel");
            auto& loop = builder_.add_for(
                *scope,
                counter,
                symbolic::Lt(counter, symbolic::integer(full)),
                symbolic::zero(),
                symbolic::add(counter, symbolic::one()),
                debug_info_
            );
            loops.push_back(panel(loop.root(), at, symbolic::mul(counter, symbolic::integer(width)), width));
        } else {
            loops.push_back(panel(*scope, at, symbolic::zero(), width));
        }
        if (tail > 0) {
            loops.push_back(panel(*scope, at, symbolic::integer(full * width), tail));
        }
        return loops;
    }

    /// Loads the panel of B from row @p first and column @p column on, @p width columns wide, from the core's L1 into
    /// an IMC array of the core's program, once for all rows.
    void load_weights(
        structured_control_flow::Sequence& scope,
        const symbolic::Expression& first,
        const symbolic::Expression& column,
        int64_t width
    ) {
        auto k_panel = symbolic::integer(problem_.k_panel);
        auto n = symbolic::integer(problem_.n);
        types::Array row(i8_, symbolic::integer(width));
        weights_ = container("_mvm_weights", types::Array(StorageType_IMC(), 16, "", row, k_panel));
        types::Pointer i8_pointer(i8_);
        auto& block = builder_.add_block(scope, {}, debug_info_);
        auto& load = builder_.add_library_node<library_nodes::ImcLoadNode>(
            block,
            debug_info_,
            math::tensor::TensorLayout(
                {k_panel, symbolic::integer(width)},
                {n, symbolic::one()},
                symbolic::add(operands_.b_offset, symbolic::add(symbolic::mul(first, n), column))
            )
        );
        builder_.add_computational_memlet(
            block, builder_.add_access(block, weights_, debug_info_), load, "_imc", {}, i8_pointer, debug_info_
        );
        builder_.add_computational_memlet(
            block, access_.add_scalar_input_access(block, operands_.b), load, "_src", {}, i8_pointer, debug_info_
        );
    }

public:
    MvmBuilder(
        sdfg::passes::LibNodeExpander::AccessNodeExpand& access,
        structured_control_flow::Sequence& sequence,
        const analysis::MvmProblem& problem,
        const DebugInfo& debug_info,
        const MvmOperands& operands
    )
        : access_(access), builder_(access.builder()), sequence_(sequence), problem_(problem), debug_info_(debug_info),
          operands_(operands) {
    }

    /// The loops over the rows of each core, one per panel of its columns.
    std::vector<MvmRowLoop> build() {
        return multiply();
    }
};

/// Whether @p loop counts from zero in unit steps to @p count.
bool counts_to(const structured_control_flow::StructuredLoop& loop, int64_t count) {
    return symbolic::eq(loop.init(), symbolic::zero()) && loop.is_contiguous() &&
           symbolic::constant(loop.num_iterations()) == count;
}

/// Whether a matmul in @p sdfg, an Int8 MatMul or an MVM, writes @p container, which both take as the pointer Y.
bool written_by_matmul(StructuredSDFG& sdfg, const std::string& container) {
    bool written = false;
    visitor::for_each_block(sdfg.root(), [&](structured_control_flow::Block& block) {
        for (auto* node : block.dataflow().library_nodes()) {
            if (!dynamic_cast<const math::tensor::MatMulNode*>(node) && !analysis::mvm_node(*node)) {
                continue;
            }
            for (auto& memlet : block.dataflow().in_edges(*node)) {
                written |= memlet.dst_conn() == "Y" &&
                           static_cast<const data_flow::AccessNode&>(memlet.src()).data() == container;
            }
        }
    });
    return written;
}

} // namespace

namespace {

/// @p type with float32 elements in place of its Int32 ones, as it is: a scalar, a pointer or an array of them.
std::unique_ptr<types::IType> with_float_elements(const types::IType& type) {
    if (auto* array = dynamic_cast<const types::Array*>(&type)) {
        auto element = with_float_elements(array->element_type());
        return std::make_unique<types::Array>(
            array->storage_type(), array->alignment(), array->initializer(), *element, array->num_elements()
        );
    }
    if (auto* pointer = dynamic_cast<const types::Pointer*>(&type); pointer && pointer->has_pointee_type()) {
        auto pointee = with_float_elements(pointer->pointee_type());
        return std::make_unique<
            types::Pointer>(pointer->storage_type(), pointer->alignment(), pointer->initializer(), *pointee);
    }
    if (dynamic_cast<const types::Scalar*>(&type) && type.primitive_type() == types::PrimitiveType::Int32) {
        return std::make_unique<
            types::Scalar>(type.storage_type(), type.alignment(), type.initializer(), types::PrimitiveType::Float);
    }
    return type.clone();
}

} // namespace

void retype_to_float(builder::StructuredSDFGBuilder& builder, const std::string& name) {
    builder.change_type(name, *with_float_elements(builder.subject().type(name)));
    visitor::for_each_block(builder.subject().root(), [&](structured_control_flow::Block& block) {
        for (auto& memlet : block.dataflow().edges()) {
            auto src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
            auto dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
            bool touches = (src && src->data() == name) || (dst && dst->data() == name);
            if (touches && memlet.base_type().primitive_type() == types::PrimitiveType::Int32) {
                memlet.set_base_type(*with_float_elements(memlet.base_type()));
            }
        }
    });
}

std::vector<MvmRowLoop> build_mvm(
    sdfg::passes::LibNodeExpander::AccessNodeExpand& access,
    structured_control_flow::Sequence& sequence,
    const analysis::MvmProblem& problem,
    const DebugInfo& debug_info,
    const MvmOperands& operands
) {
    return MvmBuilder(access, sequence, problem, debug_info, operands).build();
}

} // namespace docc::target::axelera::einsum
