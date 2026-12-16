#include "mlir/Target/SDFG/LinalgToSDFGTranslator.h"

#include <llvm/ADT/TypeSwitch.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/LogicalResult.h>
#include <string>
#include <vector>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgCustomOps.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/SDFG/SDFGTranslator.h"
#include "mlir/Target/SDFG/helper.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_nodes/math/cmath/cmath_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/batchnorm_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/broadcast_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/conv_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/cmath_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/fill_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/relu_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/sigmoid_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/elementwise_ops/tasklet_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/matmul_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/pooling_node.h"
#include "sdfg/data_flow/library_nodes/math/tensor/reduce_ops/softmax_node.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/element.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/sequence.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"

namespace mlir {
namespace sdfg {

template<typename ElemOp, ::sdfg::data_flow::TaskletCode fp_code, ::sdfg::data_flow::TaskletCode int_code>
LogicalResult translateLinalgElementwiseTaskletOp(SDFGTranslator& translator, ElemOp* op) {
    Value input1 = op->getInputs()[0];
    Value input2 = op->getInputs()[1];
    Value output = op->getOutputs()[0];
    Value result = op->getResultTensors()[0];
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    auto& builder = translator.builder();
    auto input1_container = translator.get_or_create_container(input1);
    auto input2_container = translator.get_or_create_container(input2);
    auto result_container = translator.get_or_create_container(result);

    auto input1_tensor_type = llvm::dyn_cast<TensorType>(input1.getType());
    std::unique_ptr<::sdfg::types::IType> input1_sdfg_tensor;
    if (input1_tensor_type.getRank() == 0) {
        input1_sdfg_tensor = translator.convertType(input1_tensor_type);
    } else {
        auto input1_tensor_info = translator.get_or_create_tensor_info(input1_container, input1_tensor_type);
        auto input1_element_type = translator.convertType(input1_tensor_type.getElementType());
        input1_sdfg_tensor =
            input1_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input1_element_type));
    }

    auto input2_tensor_type = llvm::dyn_cast<TensorType>(input2.getType());
    std::unique_ptr<::sdfg::types::IType> input2_sdfg_tensor;
    if (input2_tensor_type.getRank() == 0) {
        input2_sdfg_tensor = translator.convertType(input2_tensor_type);
    } else {
        auto input2_tensor_info = translator.get_or_create_tensor_info(input2_container, input2_tensor_type);
        auto input2_element_type = translator.convertType(input2_tensor_type.getElementType());
        input2_sdfg_tensor =
            input2_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input2_element_type));
    }

    auto result_tensor_type = llvm::dyn_cast<TensorType>(result.getType());
    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result_tensor_type);
    auto result_element_type = translator.convertType(result_tensor_type.getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    ::sdfg::data_flow::TaskletCode code;
    if (::sdfg::types::is_floating_point(result_sdfg_tensor->primitive_type())) {
        code = fp_code;
    } else {
        code = int_code;
    }

    // In-place reuse: if an input is a fresh, single-use matmul output of matching shape, write the
    // elementwise result into that buffer (e.g. matmul + bias add) instead of allocating a new one.
    std::string reuse_container = translator.try_inplace_reuse_container(input1, result);
    if (reuse_container.empty()) {
        reuse_container = translator.try_inplace_reuse_container(input2, result);
    }
    if (!reuse_container.empty()) {
        translator.add_reference(reuse_container, result_container, deb_info);
    } else {
        auto output_container = translator.get_or_copy_output_container(output, deb_info);
        translator.add_reference(output_container, result_container, deb_info);
    }

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input1_access = builder.add_access(block, input1_container, deb_info);
    auto& input2_access =
        *(input1_container == input2_container ? &input1_access
                                               : &builder.add_access(block, input2_container, deb_info));
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::TaskletTensorNode>(
        block, deb_info, code, "_out", std::vector<std::string>({"_in1", "_in2"}), result_sdfg_tensor->shape()
    );
    builder.add_computational_memlet(block, input1_access, libnode, "_in1", {}, *input1_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, input2_access, libnode, "_in2", {}, *input2_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "_out", {}, *result_sdfg_tensor, deb_info);

    return success();
}

template<typename ElemOp, ::sdfg::math::cmath::CMathFunction function>
LogicalResult translateLinalgElementwiseCMathOp(SDFGTranslator& translator, ElemOp* op) {
    Value input = op->getInputs()[0];
    Value output = op->getOutputs()[0];
    Value result = op->getResultTensors()[0];
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto result_container = translator.get_or_create_container(result);

    auto result_tensor_type = llvm::dyn_cast<TensorType>(result.getType());
    auto tensor_info = translator.get_or_create_tensor_info(result_container, result_tensor_type);

    auto element_type = translator.convertType(result_tensor_type.getElementType());
    auto sdfg_tensor = tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*element_type));

    // In-place reuse: if the input is a fresh, single-use matmul output of matching shape, write the
    // elementwise result into that buffer instead of allocating a new one.
    std::string reuse_container = translator.try_inplace_reuse_container(input, result);
    if (!reuse_container.empty()) {
        translator.add_reference(reuse_container, result_container, deb_info);
    } else {
        auto output_container = translator.get_or_copy_output_container(output, deb_info);
        translator.add_reference(output_container, result_container, deb_info);
    }

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input_access = builder.add_access(block, input_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::CMathTensorNode>(
        block, deb_info, function, "_out", std::vector<std::string>({"_in"}), sdfg_tensor->shape()
    );
    builder.add_computational_memlet(block, input_access, libnode, "_in", {}, *sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "_out", {}, *sdfg_tensor, deb_info);

    return success();
}

LogicalResult translateLinalgGenericOp(SDFGTranslator& translator, linalg::GenericOp* generic_op) {
    ArrayAttr iteration_types = generic_op->getIteratorTypes();
    ArrayAttr indexing_maps = generic_op->getIndexingMaps();
    OperandRange inputs = generic_op->getInputs();
    OperandRange outputs = generic_op->getOutputs();
    ResultRange results = generic_op->getResultTensors();
    if (inputs.size() + outputs.size() != indexing_maps.size()) {
        return generic_op->emitOpError("number of inputs + number of outputs != number of indexing_maps: ")
               << inputs.size() << " + " << outputs.size() << " != " << indexing_maps.size();
    }
    if (outputs.size() != results.size()) {
        return generic_op->emitOpError("number of outputs != number of results: ")
               << outputs.size() << " != " << results.size();
    }
    auto deb_info = translator.get_debug_info(generic_op->getOperationName(), generic_op->getLoc());

    // Determine all dimensions
    std::vector<int64_t> dimensions;
    std::vector<AffineMap> affine_maps;
    dimensions.reserve(iteration_types.size());
    for (size_t i = 0; i < iteration_types.size(); i++) {
        // Determine candidates
        std::vector<int64_t> candidates;
        for (size_t j = 0; j < indexing_maps.size(); j++) {
            if (!llvm::dyn_cast_or_null<AffineMapAttr>(indexing_maps[j])) {
                return generic_op->emitOpError("Currently all indexing_maps must be of type AffineMapAttr");
            }
            auto affine_map_attr = llvm::dyn_cast<AffineMapAttr>(indexing_maps[j]);
            AffineMap affine_map = affine_map_attr.getAffineMap();
            if (affine_map.getNumDims() != iteration_types.size()) {
                return generic_op->emitOpError("Affine map ")
                       << affine_map_attr << " has dimension " << affine_map.getNumDims() << " but expected "
                       << iteration_types.size();
            }
            affine_maps.push_back(affine_map);

            // Skip scalars
            if (affine_map.getNumResults() == 0) {
                continue;
            }

            // Determine tensor type
            Type type;
            if (j < inputs.size()) {
                type = inputs[j].getType();
            } else {
                type = outputs[j - inputs.size()].getType();
            }
            if (!llvm::dyn_cast_or_null<TensorType>(type)) {
                return generic_op->emitOpError("Only supports scalars or tensors for inputs/outputs for now: ") << type;
            }
            auto tensor_type = llvm::dyn_cast<TensorType>(type);
            if (tensor_type.getShape().size() != affine_map.getNumResults()) {
                return generic_op->emitOpError("Mismatch between tensor shape ")
                       << tensor_type << " and number of affine results " << affine_map_attr;
            }

            // Iterate results of affine map
            AffineExpr dim_i = getAffineDimExpr(i, affine_map.getContext());
            for (size_t k = 0; k < affine_map.getNumResults(); k++) {
                // Replace i-th dimension with k-th tensor dimension in k-th result and simplify
                AffineExpr result = affine_map.getResult(k);
                AffineExpr tensor_dim = getAffineConstantExpr(tensor_type.getShape()[k], affine_map.getContext());
                AffineExpr candidate_expr = result.replace(dim_i, tensor_dim);
                AffineExpr simplified_candidate_expr =
                    simplifyAffineExpr(candidate_expr, affine_map.getNumDims(), affine_map.getNumSymbols());

                // If simplified expression is a constant, add it to candidates
                if (simplified_candidate_expr.getKind() != AffineExprKind::Constant) {
                    continue;
                }
                auto constant_expr = llvm::dyn_cast<AffineConstantExpr>(simplified_candidate_expr);
                candidates.push_back(constant_expr.getValue());
            }
        }

        // Get the maximum of all candidates
        if (candidates.empty()) {
            return generic_op->emitOpError("Could not found candidates for dimension: ") << i;
        }
        int64_t dim = candidates.at(0);
        for (int64_t candidate : candidates) {
            if (candidate > dim) {
                dim = candidate;
            }
        }

        // Add dimension size
        dimensions.push_back(dim);
    }

    // Create containers
    auto& builder = translator.builder();
    std::vector<std::string> input_containers, output_containers, result_containers;
    input_containers.reserve(inputs.size());
    for (auto input : inputs) {
        input_containers.push_back(translator.get_or_create_container(input));
    }
    result_containers.reserve(results.size());
    for (auto result : results) {
        result_containers.push_back(translator.get_or_create_container(result));
    }

    // Create references. When the output is written elementwise (identity indexing map), try to
    // overwrite a fresh, single-use matmul input buffer in place (e.g. matmul + bias add) instead
    // of allocating a new output, saving a malloc (and its free). The reused input must also be
    // accessed elementwise (identity indexing map) so the in-place update is correct.
    output_containers.reserve(outputs.size());
    for (size_t i = 0; i < outputs.size(); i++) {
        std::string reuse_container;
        auto output_map = llvm::cast<AffineMapAttr>(indexing_maps[inputs.size() + i]).getAffineMap();
        if (output_map.isIdentity()) {
            for (size_t j = 0; j < inputs.size(); j++) {
                auto input_map = llvm::cast<AffineMapAttr>(indexing_maps[j]).getAffineMap();
                if (!input_map.isIdentity()) {
                    continue;
                }
                reuse_container = translator.try_inplace_reuse_container(inputs[j], results[i]);
                if (!reuse_container.empty()) {
                    break;
                }
            }
        }
        if (reuse_container.empty()) {
            reuse_container = translator.get_or_copy_output_container(outputs[i], deb_info);
        }
        output_containers.push_back(reuse_container);
        translator.add_reference(reuse_container, result_containers.at(i), deb_info);
    }

    // Create loops
    ::sdfg::structured_control_flow::Sequence* current_seq = &translator.insertion_point();
    std::vector<::sdfg::symbolic::Symbol> indvars;
    for (size_t i = 0; i < iteration_types.size(); i++) {
        auto attr = iteration_types[i];
        if (!llvm::dyn_cast_or_null<linalg::IteratorTypeAttr>(attr)) {
            return generic_op->emitOpError("Expected a string for attribute in iteration_types: ") << attr;
        }
        auto iterator_type_attr = llvm::dyn_cast<linalg::IteratorTypeAttr>(attr);

        auto indvar_container = builder.find_new_name("_i");
        translator.add_container(indvar_container, ::sdfg::types::Scalar(sdfg_index_type));
        auto indvar = ::sdfg::symbolic::symbol(indvar_container);
        indvars.push_back(indvar);
        auto condition = ::sdfg::symbolic::Lt(indvar, ::sdfg::symbolic::integer(dimensions.at(i)));
        auto init = ::sdfg::symbolic::zero();
        auto update = ::sdfg::symbolic::add(indvar, ::sdfg::symbolic::one());

        if (iterator_type_attr.getValue() == utils::IteratorType::reduction) {
            auto& for_loop = builder.add_for(*current_seq, indvar, condition, init, update, deb_info);
            current_seq = &for_loop.root();
        } else {
            auto& map = builder.add_map(
                *current_seq,
                indvar,
                condition,
                init,
                update,
                ::sdfg::structured_control_flow::ScheduleType_Sequential::create(),
                deb_info
            );
            current_seq = &map.root();
        }
    }

    // Create tensor mapping to scalars
    Region& region = generic_op->getRegion();
    if (region.getBlocks().size() != 1) {
        return generic_op->emitOpError(
                   "Only exactly one block for the region of linalg.generic is currently supported but found "
               )
               << region.getBlocks().size();
    }
    auto& block = region.getBlocks().front();
    if (block.getNumArguments() != inputs.size() + outputs.size()) {
        return generic_op->emitOpError("number of block arguments != number of inputs + number of outputs: ")
               << block.getNumArguments() << " != " << inputs.size() << " + " << outputs.size();
    }
    for (size_t i = 0; i < block.getNumArguments(); i++) {
        BlockArgument argument = block.getArgument(i);
        auto argument_container = translator.get_or_create_container(argument);
        auto outer_container = (i < inputs.size()) ? input_containers.at(i) : output_containers.at(i - inputs.size());
        auto outer_type = (i < inputs.size()) ? inputs[i].getType() : outputs[i - inputs.size()].getType();

        auto& sdfg_block = builder.add_block(*current_seq, {}, deb_info);
        auto& outer_access = builder.add_access(sdfg_block, outer_container, deb_info);
        auto& argument_access = builder.add_access(sdfg_block, argument_container, deb_info);
        auto& tasklet =
            builder.add_tasklet(sdfg_block, ::sdfg::data_flow::TaskletCode::assign, "_out", {"_in"}, deb_info);
        builder.add_computational_memlet(sdfg_block, tasklet, "_out", argument_access, {}, deb_info);

        if (is_sdfg_primitive(outer_type)) {
            builder.add_computational_memlet(sdfg_block, outer_access, tasklet, "_in", {}, deb_info);
        } else if (is_tensor_of_sdfg_primitive(outer_type)) {
            auto tensor_type = llvm::dyn_cast<TensorType>(outer_type);
            auto tensor_info = translator.get_or_create_tensor_info(outer_container, tensor_type);

            auto element_type = translator.convertType(tensor_type.getElementType());
            auto sdfg_tensor = tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*element_type));

            auto subset = affine_map_to_subset(affine_maps.at(i), indvars);
            builder.add_computational_memlet(sdfg_block, outer_access, tasklet, "_in", subset, *sdfg_tensor, deb_info);
        } else {
            return generic_op
                ->emitOpError("Only primitive types or tensors are supported for linalg.generic block arguments");
        }
    }

    // Translate operations in block until linalg.yield is reached
    translator.enter_sequence(*current_seq);
    for (auto& op : block.getOperations()) {
        if (auto yield_op = llvm::dyn_cast_or_null<linalg::YieldOp>(op)) {
            OperandRange values = yield_op.getValues();
            if (values.size() != results.size()) {
                return yield_op->emitOpError("emits ")
                       << values.size() << " values but linalg.generic expects " << results.size();
            }

            for (size_t i = 0; i < values.size(); i++) {
                auto value_container = translator.get_or_create_container(values[i]);

                auto& sdfg_block = builder.add_block(translator.insertion_point(), {}, deb_info);
                auto& value_access = builder.add_access(sdfg_block, value_container, deb_info);
                auto& result_access = builder.add_access(sdfg_block, result_containers.at(i), deb_info);
                auto& tasklet =
                    builder.add_tasklet(sdfg_block, ::sdfg::data_flow::TaskletCode::assign, "_out", {"_in"}, deb_info);
                builder.add_computational_memlet(sdfg_block, value_access, tasklet, "_in", {}, deb_info);

                auto tensor_type = llvm::dyn_cast<TensorType>(results[i].getType());
                auto tensor_info = translator.get_or_create_tensor_info(result_containers.at(i), tensor_type);

                auto element_type = translator.convertType(tensor_type.getElementType());
                auto sdfg_tensor = tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*element_type));

                auto subset = affine_map_to_subset(affine_maps.at(inputs.size() + i), indvars);
                builder
                    .add_computational_memlet(sdfg_block, tasklet, "_out", result_access, subset, *sdfg_tensor, deb_info);
            }
            break;
        } else if (auto index_op = llvm::dyn_cast_or_null<linalg::IndexOp>(op)) {
            uint64_t dim = index_op.getDim();
            if (dim >= indvars.size()) {
                return index_op->emitOpError("tries accessing dimension ")
                       << dim << " but maximum dimension is " << indvars.size();
            }
            auto indvar_container = indvars.at(dim)->get_name();

            Value result = index_op.getResult();
            auto result_container = translator.get_or_create_container(result);

            auto& sdfg_block = builder.add_block(translator.insertion_point(), {}, deb_info);
            auto& indvar_access = builder.add_access(sdfg_block, indvar_container, deb_info);
            auto& result_access = builder.add_access(sdfg_block, result_container, deb_info);
            auto& tasklet =
                builder.add_tasklet(sdfg_block, ::sdfg::data_flow::TaskletCode::assign, "_out", {"_in"}, deb_info);
            builder.add_computational_memlet(sdfg_block, indvar_access, tasklet, "_in", {}, deb_info);
            builder.add_computational_memlet(sdfg_block, tasklet, "_out", result_access, {}, deb_info);
        } else {
            if (failed(translateOp(translator, &op))) {
                return failure();
            }
        }
    }
    translator.exit_sequence(*current_seq);

    return success();
}

LogicalResult translateSoftmaxOp(SDFGTranslator& translator, linalg::SoftmaxOp* softmax_op) {
    Value input = softmax_op->getInput();
    Value output = softmax_op->getOutput();
    Value result = softmax_op->getResult()[0];
    int64_t dim = softmax_op->getDimension();
    auto deb_info = translator.get_debug_info(softmax_op->getOperationName(), softmax_op->getLoc());

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    auto input_tensor_type = llvm::dyn_cast<TensorType>(input.getType());
    auto input_tensor_info = translator.get_or_create_tensor_info(input_container, input_tensor_type);
    auto input_element_type = translator.convertType(input_tensor_type.getElementType());
    auto input_sdfg_tensor =
        input_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input_element_type));

    auto result_tensor_type = llvm::dyn_cast<TensorType>(result.getType());
    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result_tensor_type);
    auto result_element_type = translator.convertType(result_tensor_type.getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input_access = builder.add_access(block, input_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode = builder.add_library_node<
        ::sdfg::math::tensor::SoftmaxNode>(block, deb_info, result_sdfg_tensor->shape(), std::vector<int64_t>({dim}));
    builder.add_computational_memlet(block, input_access, libnode, "X", {}, *input_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "Y", {}, *result_sdfg_tensor, deb_info);

    return success();
}

LogicalResult translateLinalgCustomReLUOp(SDFGTranslator& translator, linalg::custom::ReLUOp* relu_op) {
    Value input = relu_op->getInput();
    Value output = relu_op->getOutput();
    Value result = relu_op->getResult();
    auto deb_info = translator.get_debug_info(relu_op->getOperationName(), relu_op->getLoc());

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    auto input_tensor_type = llvm::dyn_cast<TensorType>(input.getType());
    auto input_tensor_info = translator.get_or_create_tensor_info(input_container, input_tensor_type);
    auto input_element_type = translator.convertType(input_tensor_type.getElementType());
    auto input_sdfg_tensor =
        input_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input_element_type));

    auto result_tensor_type = llvm::dyn_cast<TensorType>(result.getType());
    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result_tensor_type);
    auto result_element_type = translator.convertType(result_tensor_type.getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input_access = builder.add_access(block, input_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode =
        builder.add_library_node<::sdfg::math::tensor::ReLUNode>(block, deb_info, result_sdfg_tensor->shape());
    builder.add_computational_memlet(block, input_access, libnode, "X", {}, *input_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "Y", {}, *result_sdfg_tensor, deb_info);

    return success();
}

LogicalResult translateLinalgCustomSigmoidOp(SDFGTranslator& translator, linalg::custom::SigmoidOp* sigmoid_op) {
    Value input = sigmoid_op->getInput();
    Value output = sigmoid_op->getOutput();
    Value result = sigmoid_op->getResult();
    auto deb_info = translator.get_debug_info(sigmoid_op->getOperationName(), sigmoid_op->getLoc());

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    auto input_tensor_type = llvm::dyn_cast<TensorType>(input.getType());
    auto input_tensor_info = translator.get_or_create_tensor_info(input_container, input_tensor_type);
    auto input_element_type = translator.convertType(input_tensor_type.getElementType());
    auto input_sdfg_tensor =
        input_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input_element_type));

    auto result_tensor_type = llvm::dyn_cast<TensorType>(result.getType());
    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result_tensor_type);
    auto result_element_type = translator.convertType(result_tensor_type.getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input_access = builder.add_access(block, input_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode =
        builder.add_library_node<::sdfg::math::tensor::SigmoidNode>(block, deb_info, result_sdfg_tensor->shape());
    builder.add_computational_memlet(block, input_access, libnode, "X", {}, *input_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "Y", {}, *result_sdfg_tensor, deb_info);

    return success();
}

LogicalResult
translateLinalgCustomBatchNorm2DNchw(SDFGTranslator& translator, linalg::custom::BatchNorm2DNchwOp* batch_norm_op) {
    Value batch = batch_norm_op->getBatch();
    Value e = batch_norm_op->getE();
    Value var = batch_norm_op->getVar();
    Value gamma = batch_norm_op->getGamma();
    Value beta = batch_norm_op->getBeta();
    Value eps = batch_norm_op->getEps();
    Value output = batch_norm_op->getOutput();
    Value result = batch_norm_op->getResult();
    auto deb_info = translator.get_debug_info(batch_norm_op->getOperationName(), batch_norm_op->getLoc());

    auto& builder = translator.builder();
    auto batch_container = translator.get_or_create_container(batch);
    auto e_container = translator.get_or_create_container(e);
    auto var_container = translator.get_or_create_container(var);
    auto gamma_container = translator.get_or_create_container(gamma);
    auto beta_container = translator.get_or_create_container(beta);
    auto eps_container = translator.get_or_create_container(eps);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    auto batch_tensor_type = llvm::dyn_cast<TensorType>(batch.getType());
    auto batch_tensor_info = translator.get_or_create_tensor_info(batch_container, batch_tensor_type);
    auto batch_element_type = translator.convertType(batch_tensor_type.getElementType());
    auto batch_sdfg_tensor =
        batch_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*batch_element_type));

    auto e_tensor_type = llvm::dyn_cast<TensorType>(e.getType());
    auto e_tensor_info = translator.get_or_create_tensor_info(e_container, e_tensor_type);
    auto e_element_type = translator.convertType(e_tensor_type.getElementType());
    auto e_sdfg_tensor = e_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*e_element_type));

    auto var_tensor_type = llvm::dyn_cast<TensorType>(var.getType());
    auto var_tensor_info = translator.get_or_create_tensor_info(var_container, var_tensor_type);
    auto var_element_type = translator.convertType(var_tensor_type.getElementType());
    auto var_sdfg_tensor = var_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*var_element_type));

    auto gamma_tensor_type = llvm::dyn_cast<TensorType>(gamma.getType());
    auto gamma_tensor_info = translator.get_or_create_tensor_info(gamma_container, gamma_tensor_type);
    auto gamma_element_type = translator.convertType(gamma_tensor_type.getElementType());
    auto gamma_sdfg_tensor =
        gamma_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*gamma_element_type));

    auto beta_tensor_type = llvm::dyn_cast<TensorType>(beta.getType());
    auto beta_tensor_info = translator.get_or_create_tensor_info(beta_container, beta_tensor_type);
    auto beta_element_type = translator.convertType(beta_tensor_type.getElementType());
    auto beta_sdfg_tensor = beta_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*beta_element_type));

    auto eps_tensor_type = llvm::dyn_cast<TensorType>(eps.getType());
    auto eps_tensor_info = translator.get_or_create_tensor_info(eps_container, eps_tensor_type);
    auto eps_element_type = translator.convertType(eps_tensor_type.getElementType());
    auto eps_sdfg_tensor = eps_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*eps_element_type));

    auto result_tensor_type = llvm::dyn_cast<TensorType>(result.getType());
    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result_tensor_type);
    auto result_element_type = translator.convertType(result_tensor_type.getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& batch_access = builder.add_access(block, batch_container, deb_info);
    auto& e_access = builder.add_access(block, e_container, deb_info);
    auto& var_access = builder.add_access(block, var_container, deb_info);
    auto& gamma_access = builder.add_access(block, gamma_container, deb_info);
    auto& beta_access = builder.add_access(block, beta_container, deb_info);
    auto& eps_access = builder.add_access(block, eps_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::BatchNormNode>(
        block, deb_info, batch_sdfg_tensor->shape(), batch_element_type->primitive_type()
    );
    builder.add_computational_memlet(block, batch_access, libnode, "Batch", {}, *batch_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, e_access, libnode, "E", {}, *e_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, var_access, libnode, "Var", {}, *var_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, gamma_access, libnode, "Gamma", {}, *gamma_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, beta_access, libnode, "Beta", {}, *beta_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, eps_access, libnode, "epsilon", {}, *eps_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "B_out", {}, *result_sdfg_tensor, deb_info);

    return success();
}

LogicalResult translateLinalgCustomConv2DNchwFchwOp(SDFGTranslator& translator, linalg::custom::Conv2DNchwFchwOp* conv_op) {
    auto input = conv_op->getInput();
    auto input_type = input.getType();
    auto weights = conv_op->getWeights();
    auto bias = conv_op->getBias();
    auto output = conv_op->getOutput();
    auto result = conv_op->getResult();
    auto deb_info = translator.get_debug_info(conv_op->getOperationName(), conv_op->getLoc());

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto weights_container = translator.get_or_create_container(weights);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    auto input_tensor_info = translator.get_or_create_tensor_info(input_container, input_type);
    auto input_element_type = translator.convertType(input_type.getElementType());
    auto input_sdfg_tensor =
        input_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input_element_type));

    auto weights_tensor_info = translator.get_or_create_tensor_info(weights_container, weights.getType());
    auto weights_element_type = translator.convertType(weights.getType().getElementType());
    auto weights_sdfg_tensor =
        weights_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*weights_element_type));

    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result.getType());
    auto result_element_type = translator.convertType(result.getType().getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    ::sdfg::symbolic::MultiExpression shape;
    for (int64_t dim : input_type.getShape()) {
        shape.push_back(::sdfg::symbolic::integer(dim));
    }
    ::sdfg::symbolic::MultiExpression kernel_shape;
    kernel_shape.push_back(::sdfg::symbolic::integer(weights.getType().getShape()[2]));
    kernel_shape.push_back(::sdfg::symbolic::integer(weights.getType().getShape()[3]));
    ::sdfg::symbolic::MultiExpression strides;
    for (int64_t stride : conv_op->getStrides()) {
        strides.push_back(::sdfg::symbolic::integer(stride));
    }
    ::sdfg::symbolic::MultiExpression pads;
    for (int64_t padding : conv_op->getPaddings()) {
        pads.push_back(::sdfg::symbolic::integer(padding));
    }
    ::sdfg::symbolic::MultiExpression dilations;
    for (int64_t dilation : conv_op->getDilations()) {
        dilations.push_back(::sdfg::symbolic::integer(dilation));
    }
    ::sdfg::symbolic::Expression output_channels = ::sdfg::symbolic::integer(weights.getType().getShape()[0]);
    ::sdfg::symbolic::Expression group = ::sdfg::symbolic::integer(conv_op->getGroups());

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input_access = builder.add_access(block, input_container, deb_info);
    auto& weights_access = builder.add_access(block, weights_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::ConvNode>(
        block, deb_info, shape, kernel_shape, strides, pads, dilations, output_channels, group, !!bias
    );
    builder.add_computational_memlet(block, input_access, libnode, "X", {}, *input_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, weights_access, libnode, "W", {}, *weights_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "Y", {}, *result_sdfg_tensor, deb_info);

    if (bias) {
        auto bias_container = translator.get_or_create_container(bias);

        auto bias_tensor_info = translator.get_or_create_tensor_info(bias_container, bias.getType());
        auto bias_element_type = translator.convertType(bias.getType().getElementType());
        auto bias_sdfg_tensor =
            bias_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*bias_element_type));

        auto& bias_access = builder.add_access(block, bias_container, deb_info);
        builder.add_computational_memlet(block, bias_access, libnode, "B", {}, *bias_sdfg_tensor, deb_info);
    }

    return success();
}

LogicalResult translateLinalgCustomPoolingNchwOp(SDFGTranslator& translator, linalg::custom::PoolingNchwOp* pooling_op) {
    auto input = pooling_op->getInput();
    auto input_type = input.getType();
    auto output = pooling_op->getOutput();
    auto result = pooling_op->getResult();
    auto deb_info = translator.get_debug_info(pooling_op->getOperationName(), pooling_op->getLoc());

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    auto input_tensor_info = translator.get_or_create_tensor_info(input_container, input_type);
    auto input_element_type = translator.convertType(input_type.getElementType());
    auto input_sdfg_tensor =
        input_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*input_element_type));

    auto result_tensor_info = translator.get_or_create_tensor_info(result_container, result.getType());
    auto result_element_type = translator.convertType(result.getType().getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    ::sdfg::math::tensor::PoolingMode mode;
    switch (pooling_op->getMethod()) {
        case linalg::custom::PoolingMethod::max:
            mode = ::sdfg::math::tensor::PoolingMode::Max;
            break;
        case linalg::custom::PoolingMethod::sum:
            mode = ::sdfg::math::tensor::PoolingMode::Sum;
            break;
    }
    ::sdfg::symbolic::MultiExpression shape;
    for (int64_t dim : input_type.getShape()) {
        shape.push_back(::sdfg::symbolic::integer(dim));
    }
    ::sdfg::symbolic::MultiExpression kernel_shape;
    for (int64_t dim : pooling_op->getKernel()) {
        kernel_shape.push_back(::sdfg::symbolic::integer(dim));
    }
    ::sdfg::symbolic::MultiExpression strides;
    for (int64_t stride : pooling_op->getStrides()) {
        strides.push_back(::sdfg::symbolic::integer(stride));
    }
    ::sdfg::symbolic::MultiExpression pads;
    for (int64_t padding : pooling_op->getPaddings()) {
        pads.push_back(::sdfg::symbolic::integer(padding));
    }
    ::sdfg::symbolic::MultiExpression dilations;
    for (int64_t dilation : pooling_op->getDilations()) {
        dilations.push_back(::sdfg::symbolic::integer(dilation));
    }

    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& input_access = builder.add_access(block, input_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);
    auto& libnode = builder.add_library_node<
        ::sdfg::math::tensor::PoolingNode>(block, deb_info, mode, shape, kernel_shape, strides, pads, dilations);
    builder.add_computational_memlet(block, input_access, libnode, "X", {}, *input_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "Y", {}, *result_sdfg_tensor, deb_info);

    return success();
}

template<typename PoolOp>
LogicalResult translateLinalgPoolingNchwOp(SDFGTranslator& translator, PoolOp* op, ::sdfg::math::tensor::PoolingMode mode);

LogicalResult translateLinalgOp(SDFGTranslator& translator, Operation* op) {
    return llvm::TypeSwitch<Operation*, LogicalResult>(op)
        .Case<linalg::AddOp>([&](linalg::AddOp add_op) {
            return translateLinalgElementwiseTaskletOp<
                linalg::AddOp,
                ::sdfg::data_flow::TaskletCode::fp_add,
                ::sdfg::data_flow::TaskletCode::int_add>(translator, &add_op);
        })
        .Case<linalg::DivOp>([&](linalg::DivOp div_op) {
            return translateLinalgElementwiseTaskletOp<
                linalg::DivOp,
                ::sdfg::data_flow::TaskletCode::fp_div,
                ::sdfg::data_flow::TaskletCode::int_sdiv>(translator, &div_op);
        })
        .Case<linalg::MulOp>([&](linalg::MulOp div_op) {
            return translateLinalgElementwiseTaskletOp<
                linalg::MulOp,
                ::sdfg::data_flow::TaskletCode::fp_mul,
                ::sdfg::data_flow::TaskletCode::int_mul>(translator, &div_op);
        })
        .Case<linalg::SubOp>([&](linalg::SubOp div_op) {
            return translateLinalgElementwiseTaskletOp<
                linalg::SubOp,
                ::sdfg::data_flow::TaskletCode::fp_sub,
                ::sdfg::data_flow::TaskletCode::int_sub>(translator, &div_op);
        })
        .Case<linalg::AbsOp>([&](linalg::AbsOp abs_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::AbsOp,
                ::sdfg::math::cmath::CMathFunction::fabs>(translator, &abs_op);
        })
        .Case<linalg::CeilOp>([&](linalg::CeilOp ceil_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::CeilOp,
                ::sdfg::math::cmath::CMathFunction::ceil>(translator, &ceil_op);
        })
        .Case<linalg::ErfOp>([&](linalg::ErfOp erf_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::ErfOp,
                ::sdfg::math::cmath::CMathFunction::erf>(translator, &erf_op);
        })
        .Case<linalg::ExpOp>([&](linalg::ExpOp exp_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::ExpOp,
                ::sdfg::math::cmath::CMathFunction::exp>(translator, &exp_op);
        })
        .Case<linalg::FloorOp>([&](linalg::FloorOp floor_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::FloorOp,
                ::sdfg::math::cmath::CMathFunction::floor>(translator, &floor_op);
        })
        .Case<linalg::LogOp>([&](linalg::LogOp log_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::LogOp,
                ::sdfg::math::cmath::CMathFunction::log>(translator, &log_op);
        })
        .Case<linalg::MaxOp>([&](linalg::MaxOp max_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::MaxOp,
                ::sdfg::math::cmath::CMathFunction::fmax>(translator, &max_op);
        })
        .Case<linalg::MinOp>([&](linalg::MinOp min_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::MinOp,
                ::sdfg::math::cmath::CMathFunction::fmin>(translator, &min_op);
        })
        .Case<linalg::PowFOp>([&](linalg::PowFOp powf_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::PowFOp,
                ::sdfg::math::cmath::CMathFunction::pow>(translator, &powf_op);
        })
        .Case<linalg::RoundOp>([&](linalg::RoundOp round_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::RoundOp,
                ::sdfg::math::cmath::CMathFunction::round>(translator, &round_op);
        })
        .Case<linalg::SqrtOp>([&](linalg::SqrtOp sqrt_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::SqrtOp,
                ::sdfg::math::cmath::CMathFunction::sqrt>(translator, &sqrt_op);
        })
        .Case<linalg::TanhOp>([&](linalg::TanhOp tanh_op) {
            return translateLinalgElementwiseCMathOp<
                linalg::TanhOp,
                ::sdfg::math::cmath::CMathFunction::tanh>(translator, &tanh_op);
        })
        .Case<linalg::BroadcastOp>([&](linalg::BroadcastOp broadcast_op) {
            return translateLinalgBroadcastOp(translator, &broadcast_op);
        })
        .Case<linalg::GenericOp>([&](linalg::GenericOp generic_op) {
            return translateLinalgGenericOp(translator, &generic_op);
        })
        .Case<linalg::FillOp>([&](linalg::FillOp fill_op) {
            return translateLinalgFillOp(translator, &fill_op);
        })
        .Case<linalg::MatmulOp>([&](linalg::MatmulOp matmul_op) {
            return translateLinalgMatmulOp(translator, &matmul_op);
        })
        .Case<linalg::BatchMatmulOp>([&](linalg::BatchMatmulOp batch_matmul_op) {
            return translateLinalgBatchMatmulOp(translator, &batch_matmul_op);
        })
        .Case<linalg::TransposeOp>([&](linalg::TransposeOp transpose_op) {
            return translateLinalgTransposeOp(translator, &transpose_op);
        })
        .Case<linalg::Conv2DNchwFchwOp>([&](linalg::Conv2DNchwFchwOp conv_op) {
            return translateLinalgConv2DNchwFchwOp(translator, &conv_op);
        })
        .Case<linalg::DepthwiseConv2DNchwChwOp>([&](linalg::DepthwiseConv2DNchwChwOp conv_op) {
            return translateLinalgDepthwiseConv2DNchwChwOp(translator, &conv_op);
        })
        .Case<linalg::PoolingNchwMaxOp>([&](linalg::PoolingNchwMaxOp pool_op) {
            return translateLinalgPoolingNchwOp(translator, &pool_op, ::sdfg::math::tensor::PoolingMode::Max);
        })
        .Case<linalg::PoolingNchwSumOp>([&](linalg::PoolingNchwSumOp pool_op) {
            return translateLinalgPoolingNchwOp(translator, &pool_op, ::sdfg::math::tensor::PoolingMode::Sum);
        })
        .Case<linalg::SoftmaxOp>([&](linalg::SoftmaxOp softmax_op) {
            return translateSoftmaxOp(translator, &softmax_op);
        })
        .Case<linalg::custom::ReLUOp>([&](linalg::custom::ReLUOp relu_op) {
            return translateLinalgCustomReLUOp(translator, &relu_op);
        })
        .Case<linalg::custom::SigmoidOp>([&](linalg::custom::SigmoidOp sigmoid_op) {
            return translateLinalgCustomSigmoidOp(translator, &sigmoid_op);
        })
        .Case<linalg::custom::BatchNorm2DNchwOp>([&](linalg::custom::BatchNorm2DNchwOp batch_norm_op) {
            return translateLinalgCustomBatchNorm2DNchw(translator, &batch_norm_op);
        })
        .Case<linalg::custom::Conv2DNchwFchwOp>([&](linalg::custom::Conv2DNchwFchwOp conv_op) {
            return translateLinalgCustomConv2DNchwFchwOp(translator, &conv_op);
        })
        .Case<linalg::custom::PoolingNchwOp>([&](linalg::custom::PoolingNchwOp pooling_op) {
            return translateLinalgCustomPoolingNchwOp(translator, &pooling_op);
        })
        .Default([&](Operation* op) {
            return op->emitError("Unknown operation from linalg dialect encountered: ") << op->getName();
        });
}

// Returns true iff every use of `result` is a linalg destination-style init operand and there is
// more than one such use. In that case each consumer copies the buffer for itself, so the fill's
// own buffer is never read directly and its materialization can be deferred.
static bool shouldDeferConstantFill(Value result) {
    int count = 0;
    for (OpOperand& use : result.getUses()) {
        auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner());
        if (!dps) {
            return false;
        }
        auto inits = dps.getDpsInits();
        unsigned begin = inits.getBeginOperandIndex();
        unsigned end = begin + static_cast<unsigned>(inits.size());
        if (use.getOperandNumber() < begin || use.getOperandNumber() >= end) {
            return false;
        }
        count++;
    }
    return count > 1;
}

LogicalResult translateLinalgFillOp(SDFGTranslator& translator, linalg::FillOp* op) {
    auto& sequence = translator.insertion_point();

    Value value = op->value();
    Value output = op->output();
    Value result = op->result();
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    // If the fill writes a constant whose result is consumed only as a linalg destination init by
    // more than one op, defer materialization: record the fill so each consumer regenerates a
    // freshly-filled array on demand instead of copying from a single shared buffer.
    if (dyn_cast_or_null<arith::ConstantOp>(value.getDefiningOp()) && shouldDeferConstantFill(result)) {
        translator.record_constant_fill(result, value);
        return success();
    }

    auto value_container = translator.get_or_create_container(value);
    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);

    translator.add_reference(output_container, result_container, deb_info);

    auto& builder = translator.builder();
    auto& block = builder.add_block(sequence, {}, deb_info);

    auto result_type = dyn_cast_or_null<RankedTensorType>(result.getType());
    if (!result_type) {
        return op->emitError("Only ranked tensor result type is supported for now");
    }

    ::sdfg::types::Scalar base_type(translator.convertType(value.getType())->primitive_type());

    auto tensor_info = translator.get_or_create_tensor_info(translator.get_or_create_container(result), result_type);

    auto tensor_type = tensor_info.get_sdfg_tensor(base_type);


    auto& lib_node = builder.add_library_node<::sdfg::math::tensor::FillNode>(block, deb_info, tensor_type->shape());

    if (auto constant_op = dyn_cast_or_null<arith::ConstantOp>(value.getDefiningOp())) {
        auto& inaccess = builder.add_constant(
            block,
            translator.convertTypedAttr(constant_op.getValue()),
            *translator.convertType(constant_op.getType()),
            deb_info
        );
        builder.add_computational_memlet(block, inaccess, lib_node, "X", {}, base_type, deb_info);
    } else {
        auto& in_access = builder.add_access(block, translator.get_or_create_container(value), deb_info);
        builder.add_computational_memlet(block, in_access, lib_node, "X", {}, base_type, deb_info);
    }

    auto& out_access = builder.add_access(block, translator.get_or_create_container(result), deb_info);
    builder.add_computational_memlet(block, out_access, lib_node, "Y", {}, *tensor_type, deb_info);

    return success();
}

LogicalResult translateLinalgMatmulOp(SDFGTranslator& translator, linalg::MatmulOp* op) {
    auto& sequence = translator.insertion_point();

    auto output = op->getOutputs()[0];
    auto result = op->getResult(0);
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    // The matmul fully overwrites its output (beta=0), so the init copy is dead.
    auto output_container =
        translator.get_or_copy_output_container(output, deb_info, /*consumer_overwrites_output=*/true);
    auto result_container = translator.get_or_create_container(result);

    translator.add_reference(output_container, result_container, deb_info);

    // For now, only handle 2D matmul with no transposes or broadcasts
    auto lhs_type = dyn_cast_or_null<RankedTensorType>(op->getOperand(0).getType());
    auto rhs_type = dyn_cast_or_null<RankedTensorType>(op->getOperand(1).getType());
    auto output_type = dyn_cast_or_null<RankedTensorType>(op->getResult(0).getType());
    if (!lhs_type || !rhs_type || !output_type || lhs_type.getRank() != 2 || rhs_type.getRank() != 2 ||
        output_type.getRank() != 2) {
        return op->emitError("Only 2D matmul is supported for now");
    }

    auto in_container_lhs = translator.get_or_create_container(op->getOperand(0));
    auto in_container_rhs = translator.get_or_create_container(op->getOperand(1));
    auto out_container = translator.get_or_create_container(op->getResult(0));

    auto& builder = translator.builder();
    auto& block = builder.add_block(sequence, {}, deb_info);

    ::sdfg::data_flow::AccessNode* lhs_access = &builder.add_access(block, in_container_lhs, deb_info);
    ::sdfg::data_flow::AccessNode* rhs_access;

    if (in_container_lhs == in_container_rhs) {
        rhs_access = lhs_access;
    } else {
        rhs_access = &builder.add_access(block, in_container_rhs, deb_info);
    }

    // Get tensor info after possible reordering
    auto& tensor_info_lhs = translator.get_or_create_tensor_info(in_container_lhs, lhs_type);
    auto& tensor_info_rhs = translator.get_or_create_tensor_info(in_container_rhs, rhs_type);
    auto& tensor_info_out = translator.get_or_create_tensor_info(out_container, output_type);

    // check if offsets are 0 for all tensors since we don't support partial tensors for now
    if (tensor_info_lhs.offset() != 0 || tensor_info_rhs.offset() != 0 || tensor_info_out.offset() != 0) {
        return op->emitError("Only tensors with 0 offset are supported for now");
    }

    ::sdfg::symbolic::MultiExpression shape_lhs;
    for (auto entry : tensor_info_lhs.shape()) {
        shape_lhs.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::symbolic::MultiExpression shape_rhs;
    for (auto entry : tensor_info_rhs.shape()) {
        shape_rhs.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::symbolic::MultiExpression shape_out;
    for (auto entry : tensor_info_out.shape()) {
        shape_out.push_back(::sdfg::symbolic::integer(entry));
    }

    ::sdfg::symbolic::MultiExpression strides_lhs;
    for (auto entry : tensor_info_lhs.strides()) {
        strides_lhs.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::symbolic::MultiExpression strides_rhs;
    for (auto entry : tensor_info_rhs.strides()) {
        strides_rhs.push_back(::sdfg::symbolic::integer(entry));
    }

    auto output_primitive_type = translator.convertType(output_type)->primitive_type();

    ::sdfg::math::tensor::TensorLayout output_layout(shape_out);

    auto& libnode = builder.add_library_node<::sdfg::math::tensor::MatMulNode>(
        block,
        deb_info,
        ::sdfg::math::tensor::TensorLayout(shape_lhs, strides_lhs),
        ::sdfg::math::tensor::TensorLayout(shape_rhs, strides_rhs),
        output_primitive_type,
        &output_layout
    );

    auto lhs_primitive_type = translator.convertType(lhs_type)->primitive_type();
    ::sdfg::types::Tensor lhs_tensor_type(lhs_primitive_type, shape_lhs, strides_lhs);
    auto rhs_primitive_type = translator.convertType(rhs_type)->primitive_type();
    ::sdfg::types::Tensor rhs_tensor_type(rhs_primitive_type, shape_rhs, strides_rhs);
    ::sdfg::types::Tensor output_tensor_type(output_primitive_type, shape_out);

    builder.add_computational_memlet(block, *lhs_access, libnode, "A", {}, lhs_tensor_type, deb_info);
    builder.add_computational_memlet(block, *rhs_access, libnode, "B", {}, rhs_tensor_type, deb_info);

    auto& write_access = builder.add_access(block, out_container, deb_info);

    builder.add_computational_memlet(block, write_access, libnode, "Y", {}, output_tensor_type, deb_info);

    return success();
}

LogicalResult translateLinalgBatchMatmulOp(SDFGTranslator& translator, linalg::BatchMatmulOp* batch_matmul_op) {
    Value lhs = batch_matmul_op->getInputs()[0];
    Value rhs = batch_matmul_op->getInputs()[1];
    Value output = batch_matmul_op->getOutputs()[0];
    Value result = batch_matmul_op->getResults()[0];
    auto deb_info = translator.get_debug_info(batch_matmul_op->getOperationName(), batch_matmul_op->getLoc());

    // The batch matmul fully overwrites its output (beta=0), so the init copy is dead.
    auto lhs_container = translator.get_or_create_container(lhs);
    auto rhs_container = translator.get_or_create_container(rhs);
    auto output_container =
        translator.get_or_copy_output_container(output, deb_info, /*consumer_overwrites_output=*/true);
    auto result_container = translator.get_or_create_container(result);

    // Handle LHS tensor info
    auto lhs_type = llvm::dyn_cast_or_null<TensorType>(lhs.getType());
    if (!lhs_type || lhs_type.getRank() != 3) {
        return batch_matmul_op->emitOpError("lhs only supports 3D tensors for now");
    }
    auto& lhs_tensor_info = translator.get_or_create_tensor_info(lhs_container, lhs_type);
    if (lhs_tensor_info.offset() != 0) {
        return batch_matmul_op->emitOpError("lhs only supports zero offset for now");
    }
    auto lhs_element_type = translator.convertType(lhs_type.getElementType());
    if (!lhs_tensor_info.has_basic_strides() && !lhs_tensor_info.has_transposed_strides_last_two_dims()) {
        // Only basic strides or transposed in the last two dimensions are supported
        lhs_container = translator.store_in_c_order(
            lhs_container, lhs_tensor_info, static_cast<::sdfg::types::Scalar&>(*lhs_element_type), deb_info
        );
        lhs_tensor_info = translator.get_or_create_tensor_info(lhs_container, lhs_type);
        lhs_element_type = translator.convertType(lhs_type.getElementType());
    }
    auto lhs_sdfg_tensor = lhs_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*lhs_element_type));

    // Handle RHS tensor info
    auto rhs_type = llvm::dyn_cast_or_null<TensorType>(rhs.getType());
    if (!rhs_type || rhs_type.getRank() != 3) {
        return batch_matmul_op->emitOpError("rhs only supports 3D tensors for now");
    }
    auto& rhs_tensor_info = translator.get_or_create_tensor_info(rhs_container, rhs_type);
    if (rhs_tensor_info.offset() != 0) {
        return batch_matmul_op->emitOpError("rhs only supports zero offset for now");
    }
    auto rhs_element_type = translator.convertType(rhs_type.getElementType());
    if (!rhs_tensor_info.has_basic_strides() && !rhs_tensor_info.has_transposed_strides_last_two_dims()) {
        // Only basic strides or transposed in the last two dimensions are supported
        rhs_container = translator.store_in_c_order(
            rhs_container, rhs_tensor_info, static_cast<::sdfg::types::Scalar&>(*rhs_element_type), deb_info
        );
        rhs_tensor_info = translator.get_or_create_tensor_info(rhs_container, rhs_type);
        rhs_element_type = translator.convertType(rhs_type.getElementType());
    }
    auto rhs_sdfg_tensor = rhs_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*rhs_element_type));

    // Handle result tensor info
    auto result_type = llvm::dyn_cast_or_null<TensorType>(result.getType());
    if (!result_type || result_type.getRank() != 3) {
        return batch_matmul_op->emitOpError("result only supports 3D tensors for now");
    }
    auto& result_tensor_info = translator.get_or_create_tensor_info(result_container, result_type);
    if (result_tensor_info.offset() != 0) {
        return batch_matmul_op->emitOpError("result only supports zero offset for now");
    }
    auto result_element_type = translator.convertType(result_type.getElementType());
    auto result_sdfg_tensor =
        result_tensor_info.get_sdfg_tensor(static_cast<::sdfg::types::Scalar&>(*result_element_type));

    translator.add_reference(output_container, result_container, deb_info);

    auto& builder = translator.builder();
    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& lhs_access = builder.add_access(block, lhs_container, deb_info);
    auto& rhs_access = (lhs_container == rhs_container) ? lhs_access
                                                        : builder.add_access(block, rhs_container, deb_info);
    auto& result_access = builder.add_access(block, result_container, deb_info);

    auto output_layout = result_tensor_info.get_tensor_layout();
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::MatMulNode>(
        block,
        deb_info,
        lhs_tensor_info.get_tensor_layout(),
        rhs_tensor_info.get_tensor_layout(),
        result_element_type->primitive_type(),
        &output_layout
    );

    builder.add_computational_memlet(block, lhs_access, libnode, "A", {}, *lhs_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, rhs_access, libnode, "B", {}, *rhs_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, result_access, libnode, "Y", {}, *result_sdfg_tensor, deb_info);

    return success();
}

LogicalResult translateLinalgTransposeOp(SDFGTranslator& translator, linalg::TransposeOp* op) {
    Value input = op->getInput();
    Value result = op->getResult()[0];
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    // Check that input and output types are ranked tensors
    auto input_tensor_type = dyn_cast_or_null<TensorType>(input.getType());
    auto result_tensor_type = dyn_cast_or_null<TensorType>(result.getType());
    if (!input_tensor_type || !result_tensor_type) {
        return op->emitError("Input and output types must be ranked tensors");
    }

    auto permutation = op->getPermutation();

    auto in_container = translator.get_or_create_container(input);
    auto out_container = translator.get_or_create_container(result);

    translator.add_reference(in_container, out_container, deb_info);

    // Compute and store tensor info for input and output tensors. This will be used for libnode generation later on.
    auto& in_tensor_info = translator.get_or_create_tensor_info(in_container, input_tensor_type);

    auto out_tensor_info = in_tensor_info.transpose(permutation);
    translator.tensor_info_map().insert({out_container, out_tensor_info});

    return success();
}

LogicalResult translateLinalgBroadcastOp(SDFGTranslator& translator, linalg::BroadcastOp* op) {
    Value input = op->getInput();
    Value init = op->getInit();
    auto results = op->getResult();
    if (results.size() != 1) {
        return op->emitError("Expected exactly one result for linalg.broadcast");
    }
    Value result = results[0];
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    // Validate tensor types
    auto input_type = dyn_cast_or_null<RankedTensorType>(input.getType());
    auto result_type = dyn_cast_or_null<RankedTensorType>(result.getType());
    if (!input_type || !result_type) {
        return op->emitError("Input and result types must be ranked tensors");
    }

    auto& builder = translator.builder();
    auto input_container = translator.get_or_create_container(input);
    auto init_container = translator.get_or_copy_output_container(init, deb_info);
    auto result_container = translator.get_or_create_container(result);

    translator.add_reference(init_container, result_container, deb_info);

    // Get element type
    auto element_type = translator.convertType(input_type.getElementType());
    ::sdfg::types::Scalar base_type(element_type->primitive_type());

    // Get tensor info for input and result
    auto& input_tensor_info = translator.get_or_create_tensor_info(input_container, input_type);
    auto input_sdfg_tensor = input_tensor_info.get_sdfg_tensor(base_type);
    auto& result_tensor_info = translator.get_or_create_tensor_info(result_container, result_type);
    auto result_sdfg_tensor = result_tensor_info.get_sdfg_tensor(base_type);

    // Build input and output shapes
    ::sdfg::symbolic::MultiExpression input_shape;
    for (auto entry : input_tensor_info.shape()) {
        input_shape.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::symbolic::MultiExpression output_shape;
    for (auto entry : result_tensor_info.shape()) {
        output_shape.push_back(::sdfg::symbolic::integer(entry));
    }

    // Create block and BroadcastNode library node
    auto& block = builder.add_block(translator.insertion_point(), {}, deb_info);
    auto& lib_node =
        builder.add_library_node<::sdfg::math::tensor::BroadcastNode>(block, deb_info, input_shape, output_shape);

    // Connect input to "X" and output to "Y"
    auto& in_access = builder.add_access(block, input_container, deb_info);
    auto& out_access = builder.add_access(block, result_container, deb_info);
    builder.add_computational_memlet(block, in_access, lib_node, "X", {}, *input_sdfg_tensor, deb_info);
    builder.add_computational_memlet(block, out_access, lib_node, "Y", {}, *result_sdfg_tensor, deb_info);

    return success();
}

LogicalResult translateLinalgDepthwiseConv2DNchwChwOp(SDFGTranslator& translator, linalg::DepthwiseConv2DNchwChwOp* op) {
    auto& sequence = translator.insertion_point();

    // Get operands
    auto input = op->getInputs()[0]; // X: [N, C, H, W]
    auto weight = op->getInputs()[1]; // W: [C, kH, kW]
    auto output = op->getOutputs()[0];
    auto result = op->getResult(0); // Y: [N, C, H_out, W_out]

    // Check if the outs operand comes from a broadcast (bias pattern).
    // In linalg, conv accumulates into outs. If outs = broadcast(bias), we connect
    // the original bias tensor to the ConvNode's "B" connector, since the ConvNode
    // initializes its internal accumulator to 0 and adds bias separately.
    Value bias_value;
    bool has_bias = false;
    if (auto broadcast_op = dyn_cast_or_null<linalg::BroadcastOp>(output.getDefiningOp())) {
        bias_value = broadcast_op.getInput();
        has_bias = true;
    }
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);
    translator.add_reference(output_container, result_container, deb_info);

    // Get tensor types
    auto input_type = dyn_cast_or_null<RankedTensorType>(input.getType());
    auto weight_type = dyn_cast_or_null<RankedTensorType>(weight.getType());
    auto result_type = dyn_cast_or_null<RankedTensorType>(result.getType());
    if (!input_type || !weight_type || !result_type) {
        return op->emitError("Only ranked tensor types are supported for depthwise conv2d");
    }
    if (input_type.getRank() != 4 || weight_type.getRank() != 3 || result_type.getRank() != 4) {
        return op->emitError("Expected 4D input/output (NCHW) and 3D weight (CHW) for depthwise conv2d");
    }

    // Get containers
    auto in_container = translator.get_or_create_container(input);
    auto w_container = translator.get_or_create_container(weight);
    auto out_container = translator.get_or_create_container(result);

    // Get element type
    auto element_type = translator.convertType(input_type.getElementType());
    auto scalar_type = static_cast<::sdfg::types::Scalar&>(*element_type);

    // Ensure inputs are in C order
    {
        auto& tensor_info_in = translator.get_or_create_tensor_info(in_container, input_type);
        in_container = translator.store_in_c_order(in_container, tensor_info_in, scalar_type, deb_info);
    }
    {
        auto& tensor_info_w = translator.get_or_create_tensor_info(w_container, weight_type);
        w_container = translator.store_in_c_order(w_container, tensor_info_w, scalar_type, deb_info);
    }

    // Get tensor info after possible reordering
    auto& final_info_in = translator.get_or_create_tensor_info(in_container, input_type);
    auto& final_info_w = translator.get_or_create_tensor_info(w_container, weight_type);
    auto& tensor_info_out = translator.get_or_create_tensor_info(out_container, result_type);

    if (final_info_in.offset() != 0 || final_info_w.offset() != 0 || tensor_info_out.offset() != 0) {
        return op->emitError("Only tensors with 0 offset are supported for depthwise conv2d");
    }

    // ConvNode expects W shape [C_out, C_in/group, kH, kW]. For depthwise conv,
    // the linalg op has 3D weight [C, kH, kW], which is logically [C, 1, kH, kW].
    // Reshape the weight tensor info to 4D so ConvNode's expand can index it correctly.
    auto channels = final_info_w.shape()[0];
    auto kH = final_info_w.shape()[1];
    auto kW = final_info_w.shape()[2];
    std::vector<int64_t> w_4d_shape = {channels, 1, kH, kW};
    auto w_4d_info = final_info_w.reshape(llvm::ArrayRef<int64_t>(w_4d_shape));
    translator.tensor_info_map()[w_container] = w_4d_info;

    // Input shape [N, C, H, W]
    std::vector<::sdfg::symbolic::Expression> shape;
    for (auto entry : final_info_in.shape()) {
        shape.push_back(::sdfg::symbolic::integer(entry));
    }

    // Kernel shape [kH, kW]
    std::vector<::sdfg::symbolic::Expression> kernel_shape;
    kernel_shape.push_back(::sdfg::symbolic::integer(kH));
    kernel_shape.push_back(::sdfg::symbolic::integer(kW));

    // Strides
    std::vector<::sdfg::symbolic::Expression> strides;
    for (int64_t s : op->getStrides().getValues<int64_t>()) {
        strides.push_back(::sdfg::symbolic::integer(s));
    }

    // No padding
    std::vector<::sdfg::symbolic::Expression> pads = {
        ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero()
    };

    // Dilations
    std::vector<::sdfg::symbolic::Expression> dilations;
    for (int64_t d : op->getDilations().getValues<int64_t>()) {
        dilations.push_back(::sdfg::symbolic::integer(d));
    }

    // Depthwise: output_channels = C, group = C
    auto output_channels = ::sdfg::symbolic::integer(channels);
    auto group = ::sdfg::symbolic::integer(channels);

    // Create block and library node
    auto& builder = translator.builder();
    auto& block = builder.add_block(sequence, {}, deb_info);
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::ConvNode>(
        block, deb_info, shape, kernel_shape, strides, pads, dilations, output_channels, group, has_bias
    );

    // Build tensor types for memlets
    auto primitive = scalar_type.primitive_type();

    ::sdfg::symbolic::MultiExpression shape_in;
    for (auto entry : final_info_in.shape()) {
        shape_in.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor input_tensor_type(primitive, shape_in);

    // Use 4D weight shape [C, 1, kH, kW] to match ConvNode's expected layout
    ::sdfg::symbolic::MultiExpression shape_w;
    for (auto entry : w_4d_info.shape()) {
        shape_w.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor weight_tensor_type(primitive, shape_w);

    ::sdfg::symbolic::MultiExpression shape_out;
    for (auto entry : tensor_info_out.shape()) {
        shape_out.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor output_tensor_type(primitive, shape_out);

    // Access nodes and memlets
    auto& x_access = builder.add_access(block, in_container, deb_info);
    auto& w_access = builder.add_access(block, w_container, deb_info);
    auto& y_access = builder.add_access(block, out_container, deb_info);

    builder.add_computational_memlet(block, x_access, libnode, "X", {}, input_tensor_type, deb_info);
    builder.add_computational_memlet(block, w_access, libnode, "W", {}, weight_tensor_type, deb_info);

    // Connect bias to ConvNode "B" connector if outs came from a broadcast
    if (has_bias) {
        auto bias_container = translator.get_or_create_container(bias_value);
        auto& b_access = builder.add_access(block, bias_container, deb_info);

        auto bias_ranked_type = dyn_cast_or_null<RankedTensorType>(bias_value.getType());
        auto& bias_tensor_info = translator.get_or_create_tensor_info(bias_container, bias_ranked_type);

        ::sdfg::symbolic::MultiExpression bias_shape;
        for (auto entry : bias_tensor_info.shape()) {
            bias_shape.push_back(::sdfg::symbolic::integer(entry));
        }
        ::sdfg::types::Tensor bias_tensor_type(primitive, bias_shape);

        builder.add_computational_memlet(block, b_access, libnode, "B", {}, bias_tensor_type, deb_info);
    }

    builder.add_computational_memlet(block, y_access, libnode, "Y", {}, output_tensor_type, deb_info);

    return success();
}

LogicalResult translateLinalgConv2DNchwFchwOp(SDFGTranslator& translator, linalg::Conv2DNchwFchwOp* op) {
    auto& sequence = translator.insertion_point();

    // Get operands
    auto input = op->getInputs()[0]; // X: [N, C_in, H, W]
    auto weight = op->getInputs()[1]; // W: [C_out, C_in/group, kH, kW]
    auto output = op->getOutputs()[0]; // accumulator (from fill or broadcast)
    auto result = op->getResult(0); // Y: [N, C_out, H_out, W_out]

    // Check if the outs operand comes from a broadcast (bias pattern).
    // In linalg, conv accumulates into outs. If outs = broadcast(bias), we connect
    // the original bias tensor to the ConvNode's "B" connector, since the ConvNode
    // initializes its internal accumulator to 0 and adds bias separately.
    Value bias_value;
    bool has_bias = false;
    if (auto broadcast_op = dyn_cast_or_null<linalg::BroadcastOp>(output.getDefiningOp())) {
        bias_value = broadcast_op.getInput();
        has_bias = true;
    }
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);
    translator.add_reference(output_container, result_container, deb_info);

    // Get tensor types
    auto input_type = dyn_cast_or_null<RankedTensorType>(input.getType());
    auto weight_type = dyn_cast_or_null<RankedTensorType>(weight.getType());
    auto result_type = dyn_cast_or_null<RankedTensorType>(result.getType());
    if (!input_type || !weight_type || !result_type) {
        return op->emitError("Only ranked tensor types are supported for conv2d");
    }
    if (input_type.getRank() != 4 || weight_type.getRank() != 4 || result_type.getRank() != 4) {
        return op->emitError("Only 4D (NCHW) conv2d is supported");
    }

    // Get containers
    auto in_container = translator.get_or_create_container(input);
    auto w_container = translator.get_or_create_container(weight);
    auto out_container = translator.get_or_create_container(result);

    // Get tensor info and element type
    auto element_type = translator.convertType(input_type.getElementType());
    auto scalar_type = static_cast<::sdfg::types::Scalar&>(*element_type);

    // Ensure inputs are in C order (ConvNode requires contiguous data)
    {
        auto& tensor_info_in = translator.get_or_create_tensor_info(in_container, input_type);
        in_container = translator.store_in_c_order(in_container, tensor_info_in, scalar_type, deb_info);
    }
    {
        auto& tensor_info_w = translator.get_or_create_tensor_info(w_container, weight_type);
        w_container = translator.store_in_c_order(w_container, tensor_info_w, scalar_type, deb_info);
    }

    // Get tensor info after possible reordering
    auto& final_info_in = translator.get_or_create_tensor_info(in_container, input_type);
    auto& final_info_w = translator.get_or_create_tensor_info(w_container, weight_type);
    auto& tensor_info_out = translator.get_or_create_tensor_info(out_container, result_type);

    // Check offsets are 0
    if (final_info_in.offset() != 0 || final_info_w.offset() != 0 || tensor_info_out.offset() != 0) {
        return op->emitError("Only tensors with 0 offset are supported for conv2d");
    }

    // Build ConvNode parameters

    // Input shape [N, C_in, H, W]
    std::vector<::sdfg::symbolic::Expression> shape;
    for (auto entry : final_info_in.shape()) {
        shape.push_back(::sdfg::symbolic::integer(entry));
    }

    // Kernel shape [kH, kW] from weight dims 2, 3
    std::vector<::sdfg::symbolic::Expression> kernel_shape;
    kernel_shape.push_back(::sdfg::symbolic::integer(final_info_w.shape()[2]));
    kernel_shape.push_back(::sdfg::symbolic::integer(final_info_w.shape()[3]));

    // Strides from op attribute
    std::vector<::sdfg::symbolic::Expression> strides;
    for (int64_t s : op->getStrides().getValues<int64_t>()) {
        strides.push_back(::sdfg::symbolic::integer(s));
    }

    // No padding (padding not supported)
    std::vector<::sdfg::symbolic::Expression> pads = {
        ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero()
    };

    // Dilations from op attribute
    std::vector<::sdfg::symbolic::Expression> dilations;
    for (int64_t d : op->getDilations().getValues<int64_t>()) {
        dilations.push_back(::sdfg::symbolic::integer(d));
    }

    // Output channels = weight shape[0] (C_out)
    auto output_channels = ::sdfg::symbolic::integer(final_info_w.shape()[0]);

    // Group = 1 (standard convolution, no groups in NCHW-FCHW)
    auto group = ::sdfg::symbolic::one();

    // Create block and library node
    auto& builder = translator.builder();
    auto& block = builder.add_block(sequence, {}, deb_info);
    auto& libnode = builder.add_library_node<::sdfg::math::tensor::ConvNode>(
        block, deb_info, shape, kernel_shape, strides, pads, dilations, output_channels, group, has_bias
    );

    // Build tensor types for memlets (all C-order after store_in_c_order)
    auto primitive = scalar_type.primitive_type();

    ::sdfg::symbolic::MultiExpression shape_in;
    for (auto entry : final_info_in.shape()) {
        shape_in.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor input_tensor_type(primitive, shape_in);

    ::sdfg::symbolic::MultiExpression shape_w;
    for (auto entry : final_info_w.shape()) {
        shape_w.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor weight_tensor_type(primitive, shape_w);

    ::sdfg::symbolic::MultiExpression shape_out;
    for (auto entry : tensor_info_out.shape()) {
        shape_out.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor output_tensor_type(primitive, shape_out);

    // Access nodes and memlets
    auto& x_access = builder.add_access(block, in_container, deb_info);
    auto& w_access = builder.add_access(block, w_container, deb_info);
    auto& y_access = builder.add_access(block, out_container, deb_info);

    builder.add_computational_memlet(block, x_access, libnode, "X", {}, input_tensor_type, deb_info);
    builder.add_computational_memlet(block, w_access, libnode, "W", {}, weight_tensor_type, deb_info);

    // Connect bias to ConvNode "B" connector if outs came from a broadcast
    if (has_bias) {
        auto bias_container = translator.get_or_create_container(bias_value);
        auto& b_access = builder.add_access(block, bias_container, deb_info);

        auto bias_ranked_type = dyn_cast_or_null<RankedTensorType>(bias_value.getType());
        auto& bias_tensor_info = translator.get_or_create_tensor_info(bias_container, bias_ranked_type);

        ::sdfg::symbolic::MultiExpression bias_shape;
        for (auto entry : bias_tensor_info.shape()) {
            bias_shape.push_back(::sdfg::symbolic::integer(entry));
        }
        ::sdfg::types::Tensor bias_tensor_type(primitive, bias_shape);

        builder.add_computational_memlet(block, b_access, libnode, "B", {}, bias_tensor_type, deb_info);
    }

    builder.add_computational_memlet(block, y_access, libnode, "Y", {}, output_tensor_type, deb_info);

    return success();
}

template<typename PoolOp>
LogicalResult translateLinalgPoolingNchwOp(SDFGTranslator& translator, PoolOp* op, ::sdfg::math::tensor::PoolingMode mode) {
    auto& sequence = translator.insertion_point();

    // Pooling ops have inputs[0] = data, inputs[1] = window (fake tensor defining kernel shape)
    auto input = op->getInputs()[0]; // X: [N, C, H, W]
    auto window = op->getInputs()[1]; // window tensor defining kernel shape
    auto output = op->getOutputs()[0];
    auto result = op->getResult(0); // Y: [N, C, H_out, W_out]
    auto deb_info = translator.get_debug_info(op->getOperationName(), op->getLoc());

    auto output_container = translator.get_or_copy_output_container(output, deb_info);
    auto result_container = translator.get_or_create_container(result);
    translator.add_reference(output_container, result_container, deb_info);

    // Get tensor types
    auto input_type = dyn_cast_or_null<RankedTensorType>(input.getType());
    auto window_type = dyn_cast_or_null<RankedTensorType>(window.getType());
    auto result_type = dyn_cast_or_null<RankedTensorType>(result.getType());
    if (!input_type || !window_type || !result_type) {
        return op->emitError("Only ranked tensor types are supported for pooling");
    }
    if (input_type.getRank() != 4 || result_type.getRank() != 4) {
        return op->emitError("Only 4D (NCHW) pooling is supported");
    }

    // Get containers
    auto in_container = translator.get_or_create_container(input);
    auto out_container = translator.get_or_create_container(result);

    // Get element type
    auto element_type = translator.convertType(input_type.getElementType());
    auto scalar_type = static_cast<::sdfg::types::Scalar&>(*element_type);

    // Ensure input is in C order
    {
        auto& tensor_info_in = translator.get_or_create_tensor_info(in_container, input_type);
        in_container = translator.store_in_c_order(in_container, tensor_info_in, scalar_type, deb_info);
    }

    auto& final_info_in = translator.get_or_create_tensor_info(in_container, input_type);
    auto& tensor_info_out = translator.get_or_create_tensor_info(out_container, result_type);

    if (final_info_in.offset() != 0 || tensor_info_out.offset() != 0) {
        return op->emitError("Only tensors with 0 offset are supported for pooling");
    }

    // Input shape [N, C, H, W]
    std::vector<::sdfg::symbolic::Expression> shape;
    for (auto entry : final_info_in.shape()) {
        shape.push_back(::sdfg::symbolic::integer(entry));
    }

    // Kernel shape from window tensor (spatial dims only: window is [kH, kW])
    std::vector<::sdfg::symbolic::Expression> kernel_shape;
    for (int64_t i = 0; i < window_type.getRank(); ++i) {
        kernel_shape.push_back(::sdfg::symbolic::integer(window_type.getShape()[i]));
    }

    // Strides
    std::vector<::sdfg::symbolic::Expression> strides;
    for (int64_t s : op->getStrides().template getValues<int64_t>()) {
        strides.push_back(::sdfg::symbolic::integer(s));
    }

    // No padding
    std::vector<::sdfg::symbolic::Expression> pads = {
        ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero(), ::sdfg::symbolic::zero()
    };

    // Dilations
    std::vector<::sdfg::symbolic::Expression> dilations;
    for (int64_t d : op->getDilations().template getValues<int64_t>()) {
        dilations.push_back(::sdfg::symbolic::integer(d));
    }

    // Create block and PoolingNode
    auto& builder = translator.builder();
    auto& block = builder.add_block(sequence, {}, deb_info);
    auto& libnode = builder.add_library_node<
        ::sdfg::math::tensor::PoolingNode>(block, deb_info, mode, shape, kernel_shape, strides, pads, dilations);

    // Build tensor types for memlets
    auto primitive = scalar_type.primitive_type();

    ::sdfg::symbolic::MultiExpression shape_in;
    for (auto entry : final_info_in.shape()) {
        shape_in.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor input_tensor_type(primitive, shape_in);

    ::sdfg::symbolic::MultiExpression shape_out;
    for (auto entry : tensor_info_out.shape()) {
        shape_out.push_back(::sdfg::symbolic::integer(entry));
    }
    ::sdfg::types::Tensor output_tensor_type(primitive, shape_out);

    // Access nodes and memlets
    auto& x_access = builder.add_access(block, in_container, deb_info);
    auto& y_access = builder.add_access(block, out_container, deb_info);

    builder.add_computational_memlet(block, x_access, libnode, "X", {}, input_tensor_type, deb_info);
    builder.add_computational_memlet(block, y_access, libnode, "Y", {}, output_tensor_type, deb_info);

    return success();
}

} // namespace sdfg
} // namespace mlir
