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

    sdfg::symbolic::Symbol loop_variable(const std::string& prefix) {
        return sdfg::symbolic::symbol(container(prefix, i64_));
    }

    /// What every panel of a core's columns shares: the core, and the matrix of a batch.
    struct CoreMatrix {
        sdfg::symbolic::Expression core;
        sdfg::symbolic::Expression matrix;
    };

    /// The MVMs of @p width columns of each core's block, from @p column of the block on, into @p scope: in panels of
    /// the reduction, each of the core's rows of A after the other; their loop.
    MvmRowLoop panel(
        structured_control_flow::Sequence& scope, const CoreMatrix& at, const sdfg::symbolic::Expression& column, int64_t width
    ) {
        auto* inner = &scope;
        sdfg::symbolic::Expression first = sdfg::symbolic::zero();
        sdfg::symbolic::Condition accumulate = operands_.accumulate ? sdfg::symbolic::__true__() : sdfg::symbolic::__false__();
        auto panels = problem_.k / problem_.k_panel;
        if (panels > 1) {
            auto panel = loop_variable("mvm_panel");
            auto& loop = builder_.add_for(
                *inner,
                panel,
                sdfg::symbolic::Lt(panel, sdfg::symbolic::integer(panels)),
                sdfg::symbolic::zero(),
                sdfg::symbolic::add(panel, sdfg::symbolic::one()),
                debug_info_
            );
            inner = &loop.root();
            first = sdfg::symbolic::mul(panel, sdfg::symbolic::integer(problem_.k_panel));
            accumulate = operands_.accumulate ? accumulate : sdfg::symbolic::Lt(sdfg::symbolic::zero(), panel);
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
        const sdfg::symbolic::Expression& column,
        int64_t width,
        const sdfg::symbolic::Expression& first,
        const sdfg::symbolic::Condition& accumulate,
        int64_t rows_per_core
    ) {
        auto row = loop_variable("mvm_row");
        auto& rows = builder_.add_for(
            scope,
            row,
            sdfg::symbolic::Lt(row, sdfg::symbolic::integer(rows_per_core)),
            sdfg::symbolic::zero(),
            sdfg::symbolic::add(row, sdfg::symbolic::one()),
            debug_info_
        );
        auto& block = builder_.add_block(rows.root(), {}, debug_info_);
        auto one = sdfg::symbolic::one();
        auto n = sdfg::symbolic::integer(problem_.n);
        auto k = sdfg::symbolic::integer(problem_.k);
        auto k_panel = sdfg::symbolic::integer(problem_.k_panel);
        // The cores of a row of the grid share their rows of A, those of a column their columns of B.
        sdfg::symbolic::Expression row_block = at.core;
        sdfg::symbolic::Expression column_block = at.core;
        if (problem_.row_cores > 1 && problem_.column_cores > 1) {
            row_block = sdfg::symbolic::div(at.core, sdfg::symbolic::integer(problem_.column_cores));
            column_block = sdfg::symbolic::mod(at.core, sdfg::symbolic::integer(problem_.column_cores));
        }
        sdfg::symbolic::Expression i = row;
        sdfg::symbolic::Expression j = column;
        if (problem_.row_cores > 1) {
            i = sdfg::symbolic::add(sdfg::symbolic::mul(row_block, sdfg::symbolic::integer(rows_per_core)), row);
        }
        if (problem_.column_cores > 1) {
            j = sdfg::symbolic::add(sdfg::symbolic::mul(column_block, sdfg::symbolic::integer(problem_.core_columns())), column);
        }
        auto columns = sdfg::symbolic::integer(width);
        auto in_matrix = [&](int64_t elements, const sdfg::symbolic::Expression& offset) {
            return sdfg::symbolic::add(sdfg::symbolic::mul(at.matrix, sdfg::symbolic::integer(elements)), offset);
        };
        math::tensor::TensorLayout layout_a(
            {one, k_panel},
            {k, one},
            sdfg::symbolic::add(operands_.a_offset, in_matrix(problem_.m * problem_.k, sdfg::symbolic::add(sdfg::symbolic::mul(i, k), first)))
        );
        math::tensor::TensorLayout layout_b(
            {k_panel, columns},
            {n, one},
            sdfg::symbolic::add(operands_.b_offset, in_matrix(problem_.k * problem_.n, sdfg::symbolic::add(sdfg::symbolic::mul(first, n), j)))
        );
        math::tensor::TensorLayout layout_y(
            {one, columns},
            {n, one},
            sdfg::symbolic::add(operands_.y_offset, in_matrix(problem_.m * problem_.n, sdfg::symbolic::add(sdfg::symbolic::mul(i, n), j)))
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
        sdfg::symbolic::Expression core = sdfg::symbolic::zero();
        auto* scope = &sequence_;
        if (!operands_.in_program) {
            auto counter = loop_variable("mvm_core");
            auto& cores = builder_.add_map(
                sequence_,
                counter,
                sdfg::symbolic::Lt(counter, sdfg::symbolic::integer(problem_.cores())),
                sdfg::symbolic::zero(),
                sdfg::symbolic::add(counter, sdfg::symbolic::one()),
                ScheduleType_Axelera::create(Level::Core, problem_.cores()),
                debug_info_
            );
            scope = &cores.root();
            core = counter;
        }
        // A batch runs its matrices one after the other on every core of a grid, each grid its block of them.
        auto grid = problem_.row_cores * problem_.column_cores;
        auto matrices = problem_.batch / problem_.batch_cores;
        sdfg::symbolic::Expression grid_core = core;
        sdfg::symbolic::Expression matrix = sdfg::symbolic::zero();
        if (problem_.batch_cores > 1) {
            matrix = sdfg::symbolic::mul(sdfg::symbolic::div(core, sdfg::symbolic::integer(grid)), sdfg::symbolic::integer(matrices));
            if (grid > 1) {
                grid_core = sdfg::symbolic::mod(core, sdfg::symbolic::integer(grid));
            }
        }
        if (matrices > 1) {
            auto counter = loop_variable("mvm_matrix");
            auto& loop = builder_.add_for(
                *scope,
                counter,
                sdfg::symbolic::Lt(counter, sdfg::symbolic::integer(matrices)),
                sdfg::symbolic::zero(),
                sdfg::symbolic::add(counter, sdfg::symbolic::one()),
                debug_info_
            );
            scope = &loop.root();
            matrix = sdfg::symbolic::add(matrix, counter);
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
                sdfg::symbolic::Lt(counter, sdfg::symbolic::integer(full)),
                sdfg::symbolic::zero(),
                sdfg::symbolic::add(counter, sdfg::symbolic::one()),
                debug_info_
            );
            loops.push_back(panel(loop.root(), at, sdfg::symbolic::mul(counter, sdfg::symbolic::integer(width)), width));
        } else {
            loops.push_back(panel(*scope, at, sdfg::symbolic::zero(), width));
        }
        if (tail > 0) {
            loops.push_back(panel(*scope, at, sdfg::symbolic::integer(full * width), tail));
        }
        return loops;
    }

    /// Loads the panel of B from row @p first and column @p column on, @p width columns wide, from the core's L1 into
    /// an IMC array of the core's program, once for all rows.
    void load_weights(
        structured_control_flow::Sequence& scope,
        const sdfg::symbolic::Expression& first,
        const sdfg::symbolic::Expression& column,
        int64_t width
    ) {
        auto k_panel = sdfg::symbolic::integer(problem_.k_panel);
        auto n = sdfg::symbolic::integer(problem_.n);
        types::Array row(i8_, sdfg::symbolic::integer(width));
        weights_ = container("_mvm_weights", types::Array(StorageType_IMC(), 16, "", row, k_panel));
        types::Pointer i8_pointer(i8_);
        auto& block = builder_.add_block(scope, {}, debug_info_);
        auto& load = builder_.add_library_node<library_nodes::ImcLoadNode>(
            block,
            debug_info_,
            math::tensor::TensorLayout(
                {k_panel, sdfg::symbolic::integer(width)},
                {n, sdfg::symbolic::one()},
                sdfg::symbolic::add(operands_.b_offset, sdfg::symbolic::add(sdfg::symbolic::mul(first, n), column))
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
    return sdfg::symbolic::eq(loop.init(), sdfg::symbolic::zero()) && loop.is_contiguous() &&
           sdfg::symbolic::constant(loop.num_iterations()) == count;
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
    builder.change_type(name, *with_float_elements(*builder.declared_type(name)));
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
