#include "sdfg/targets/cuda/transformations/cuda_parallelize_nested_map.h"
#include <gtest/gtest.h>


#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/tasklet.h"
#include "sdfg/function.h"
#include "sdfg/structured_control_flow/map.h"
#include "sdfg/structured_control_flow/reduce.h"
#include "sdfg/symbolic/symbolic.h"

#include "sdfg/targets/cuda/cuda.h"
#include "sdfg_debug_dump.h"

namespace sdfg::cuda {

TEST(CUDANestedParallelismTransformation, AddYDimension) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map2, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));

    transformation.apply(builder, analysis_manager);

    EXPECT_EQ(map.schedule_type().value(), cuda::ScheduleType_CUDA::value());
    EXPECT_EQ(ScheduleType_CUDA::dimension(map.schedule_type()), cuda::CUDADimension::X);
    EXPECT_TRUE(symbolic::eq(cuda::ScheduleType_CUDA::block_size(map.schedule_type()), symbolic::integer(32)));

    EXPECT_EQ(map2.schedule_type().value(), cuda::ScheduleType_CUDA::value());
    EXPECT_EQ(ScheduleType_CUDA::dimension(map2.schedule_type()), cuda::CUDADimension::Y);
    EXPECT_TRUE(symbolic::eq(cuda::ScheduleType_CUDA::block_size(map2.schedule_type()), symbolic::integer(4)));

    EXPECT_EQ(map3.schedule_type().value(), ScheduleType_Sequential::value());
}

TEST(CUDANestedParallelismTransformation, ReduceWithOpaqueAccumulator) {
    // The accumulator is declared `void*`; the reduce body accesses it as float, which the atomics support.
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    builder.add_container("i", int_desc);
    builder.add_container("j", int_desc);
    builder.add_container("__daisy_cuda_A", pointer_type);
    builder.add_container("__daisy_cuda_acc", types::Pointer());

    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));
    auto i = symbolic::symbol("i");
    auto& map = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(100)),
        symbolic::zero(),
        symbolic::add(i, symbolic::one()),
        cuda_schedule
    );

    auto j = symbolic::symbol("j");
    auto& reduce = builder.add_reduce(
        map.root(),
        j,
        symbolic::Lt(j, symbolic::integer(40)),
        symbolic::zero(),
        symbolic::add(j, symbolic::one()),
        {structured_control_flow::ReductionInfo{structured_control_flow::ReductionOperation::Add, "__daisy_cuda_acc"}},
        ScheduleType_Sequential::create()
    );

    // acc[i] = acc[i] + A[i * 40 + j]
    auto& block = builder.add_block(reduce.root());
    auto& a_access = builder.add_access(block, "__daisy_cuda_A");
    auto& acc_in = builder.add_access(block, "__daisy_cuda_acc");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in0", "_in1"});
    auto& acc_out = builder.add_access(block, "__daisy_cuda_acc");
    builder.add_computational_memlet(block, acc_in, tasklet, "_in0", {i}, pointer_type);
    builder.add_computational_memlet(
        block, a_access, tasklet, "_in1", {symbolic::add(symbolic::mul(i, symbolic::integer(40)), j)}, pointer_type
    );
    builder.add_computational_memlet(block, tasklet, "_out", acc_out, {i}, pointer_type);

    transformations::CUDAParallelizeNestedMap transformation(reduce, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());
    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, AddZDimension) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(schedule2, CUDADimension::Y);
    ScheduleType_CUDA::block_size(schedule2, symbolic::integer(8));

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map3, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));

    transformation.apply(builder, analysis_manager);

    EXPECT_EQ(map.schedule_type().value(), cuda::ScheduleType_CUDA::value());
    EXPECT_EQ(ScheduleType_CUDA::dimension(map.schedule_type()), cuda::CUDADimension::X);
    EXPECT_TRUE(symbolic::eq(cuda::ScheduleType_CUDA::block_size(map.schedule_type()), symbolic::integer(32)));

    EXPECT_EQ(map2.schedule_type().value(), cuda::ScheduleType_CUDA::value());
    EXPECT_EQ(ScheduleType_CUDA::dimension(map2.schedule_type()), cuda::CUDADimension::Y);
    EXPECT_TRUE(symbolic::eq(cuda::ScheduleType_CUDA::block_size(map2.schedule_type()), symbolic::integer(8)));

    EXPECT_EQ(map3.schedule_type().value(), cuda::ScheduleType_CUDA::value());
    EXPECT_EQ(ScheduleType_CUDA::dimension(map3.schedule_type()), cuda::CUDADimension::Z);
    EXPECT_TRUE(symbolic::eq(cuda::ScheduleType_CUDA::block_size(map3.schedule_type()), symbolic::integer(4)));
}

TEST(CUDANestedParallelismTransformation, AddNoDimension) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::Z);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map2, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, AlreadyParallel) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(schedule2, CUDADimension::Y);

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map2, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, NoDirectCUDAParent) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map3, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, OutermostLoop) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_Sequential::create();

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, NonZeroStart) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& kndvar = builder.add_container("k", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    // Create a map with CUDA schedule
    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(40));
    auto init2 = symbolic::integer(1);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    ScheduleType schedule3 = ScheduleType_Sequential::create();

    auto condition3 = symbolic::Lt(symbolic::symbol("k"), symbolic::integer(200));
    auto init3 = symbolic::integer(0);
    auto update3 = symbolic::add(symbolic::symbol("k"), symbolic::integer(1));

    auto& map3 = builder.add_map(map2.root(), symbolic::symbol("k"), condition3, init3, update3, schedule3);


    auto& block = builder.add_block(map3.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block,
        tasklet,
        "out_",
        access,
        {symbolic::add(symbolic::add(symbolic::symbol("i"), symbolic::symbol("j")), symbolic::symbol("k"))},
        pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map2, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, GridSizeExceedsYZLimit) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    // 524288 iterations with block_size=8 -> grid_size=65536, exceeds Y/Z limit of 65535
    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(524288));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    auto& block = builder.add_block(map2.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block, tasklet, "out_", access, {symbolic::add(symbolic::symbol("i"), symbolic::symbol("j"))}, pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map2, 8);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, GridSizeWithinYZLimit) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    auto& indvar = builder.add_container("i", int_desc);
    auto& jndvar = builder.add_container("j", int_desc);
    auto& A_device = builder.add_container("__daisy_cuda_A", pointer_type);
    auto& B_host = builder.add_container("B", base_desc);

    ScheduleType cuda_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(cuda_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(cuda_schedule, symbolic::integer(32));

    auto condition = symbolic::Lt(symbolic::symbol("i"), symbolic::integer(100));
    auto init = symbolic::integer(0);
    auto update = symbolic::add(symbolic::symbol("i"), symbolic::integer(1));

    auto& map = builder.add_map(root, symbolic::symbol("i"), condition, init, update, cuda_schedule);

    ScheduleType schedule2 = ScheduleType_Sequential::create();

    // 524280 iterations with block_size=8 -> grid_size=65535, exactly at Y/Z limit
    auto condition2 = symbolic::Lt(symbolic::symbol("j"), symbolic::integer(524280));
    auto init2 = symbolic::integer(0);
    auto update2 = symbolic::add(symbolic::symbol("j"), symbolic::integer(1));

    auto& map2 = builder.add_map(map.root(), symbolic::symbol("j"), condition2, init2, update2, schedule2);

    auto& block = builder.add_block(map2.root());
    auto& access = builder.add_access(block, "__daisy_cuda_A");
    auto& tasklet = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& constant = builder.add_constant(block, "0.0f", types::Scalar(types::PrimitiveType::Float));

    builder.add_computational_memlet(block, constant, tasklet, "in_", {}, types::Scalar(types::PrimitiveType::Float));
    builder.add_computational_memlet(
        block, tasklet, "out_", access, {symbolic::add(symbolic::symbol("i"), symbolic::symbol("j"))}, pointer_type
    );

    auto& block2 = builder.add_block(root);
    auto& access2 = builder.add_access(block2, "__daisy_cuda_A");
    auto& tasklet2 = builder.add_tasklet(block2, data_flow::TaskletCode::assign, "out_", {"in_"});
    auto& access_B = builder.add_access(block2, "B");

    builder.add_computational_memlet(block2, access2, tasklet2, "in_", {symbolic::zero()}, pointer_type);
    builder.add_computational_memlet(block2, tasklet2, "out_", access_B, {}, base_desc);

    transformations::CUDAParallelizeNestedMap transformation(map2, 8);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
}

// ---------------------------------------------------------------------------
// Sibling accumulation replication (softmax-style kernel, cf.
// kernel___docc_GraphModule_770.cu): an outer X-dimension CUDA map whose body
// contains a sibling *reduce* loop that accumulates into a shared buffer
// (`acc[i] = acc[i] + P[...]`, a read-modify-write) next to a plain *map* loop.
// Folding a new grid dimension for the map loop replicates the reduce across the
// new dimension's threads, which race on the shared accumulator. Parallelizing the
// map loop must therefore be rejected - unless the accumulator is privatizable
// (loop-local) or the reduction is itself parallelized.
// ---------------------------------------------------------------------------

TEST(CUDANestedParallelismTransformation, SiblingAccumulationBlocksNestedParallelism) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    builder.add_container("i", int_desc);
    builder.add_container("r", int_desc);
    builder.add_container("m", int_desc);
    builder.add_container("P", pointer_type, true); // input argument
    builder.add_container("acc", pointer_type, true); // reduction accumulator (escapes the kernel)
    builder.add_container("Out", pointer_type, true); // output argument

    auto i = symbolic::symbol("i");
    auto r = symbolic::symbol("r");
    auto m = symbolic::symbol("m");

    // Outer X-dimension CUDA map (the kernel scope).
    ScheduleType outer_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(outer_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(outer_schedule, symbolic::integer(32));
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(16384)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        outer_schedule
    );

    // Sibling 1: sequential reduce loop accumulating into acc[i] (read-modify-write).
    auto& reduce = builder.add_map(
        outer.root(),
        r,
        symbolic::Lt(r, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(r, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(reduce.root());
        auto& acc_in = builder.add_access(block, "acc");
        auto& p_in = builder.add_access(block, "P");
        auto& acc_out = builder.add_access(block, "acc");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, acc_in, tk, "_in1", {i}, pointer_type);
        builder.add_computational_memlet(
            block, p_in, tk, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(32)), r)}, pointer_type
        );
        builder.add_computational_memlet(block, tk, "_out", acc_out, {i}, pointer_type);
    }

    // Sibling 2 (target): sequential map loop doing a plain store.
    auto& target = builder.add_map(
        outer.root(),
        m,
        symbolic::Lt(m, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(m, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(target.root());
        auto& p_in = builder.add_access(block, "P");
        auto& out = builder.add_access(block, "Out");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
        auto idx = symbolic::add(symbolic::mul(i, symbolic::integer(32)), m);
        builder.add_computational_memlet(block, p_in, tk, "in_", {idx}, pointer_type);
        builder.add_computational_memlet(block, tk, "out_", out, {idx}, pointer_type);
    }

    transformations::CUDAParallelizeNestedMap transformation(target, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    // The sibling reduce accumulates on an escaping buffer; replicating it is unsafe.
    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));
}

/**
 * Reproduced a problem seen in npbench gesummv, where a map contains a nested map-reduce constellation that does not
 *get fused into a single reduce-loop
 **/
TEST(CUDANestedParallelismTransformation, SiblingMismatchedIterationsRejected) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    builder.add_container("N", int_desc, true);
    builder.add_container("i", int_desc);
    builder.add_container("r", int_desc);
    builder.add_container("m", int_desc);
    builder.add_container("alpha", base_desc, true);
    builder.add_container("P", pointer_type, true); // input argument
    builder.add_container("acc", pointer_type, true); // reduction accumulator (escapes the kernel)
    builder.add_container("T", pointer_type, true); // intermediary
    builder.add_container("Out", pointer_type, true); // result

    auto i = symbolic::symbol("i");
    auto r = symbolic::symbol("r");
    auto m = symbolic::symbol("m");

    // Outer X-dimension CUDA map (the kernel scope).
    ScheduleType outer_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(outer_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(outer_schedule, symbolic::integer(32));
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        outer_schedule
    );

    // Sibling 1 (target): sequential map loop doing a plain store.
    auto& target = builder.add_map(
        outer.root(),
        m,
        symbolic::Lt(m, symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(m, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(target.root());
        auto& p_in = builder.add_access(block, "P");
        auto& alpha = builder.add_access(block, "alpha");
        auto& t_out = builder.add_access(block, "T");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "out_", {"in1_", "in2_"});
        auto idx = symbolic::add(symbolic::mul(i, symbolic::symbol("N")), m);
        builder.add_computational_memlet(block, p_in, tk, "in1_", {idx}, pointer_type);
        builder.add_computational_memlet(block, alpha, tk, "in2_", {}, base_desc);
        builder.add_computational_memlet(block, tk, "out_", t_out, {idx}, pointer_type);
    }

    {
        auto& init_block = builder.add_block(outer.root());
        auto& init_access = builder.add_access(init_block, "acc");
        auto& init_constant = builder.add_constant(init_block, "0.0f", types::Scalar(types::PrimitiveType::Float));
        auto& init_tasklet = builder.add_tasklet(init_block, data_flow::TaskletCode::assign, "out_", {"in_"});
        builder.add_computational_memlet(init_block, init_constant, init_tasklet, "in_", {}, base_desc);
        builder.add_computational_memlet(init_block, init_tasklet, "out_", init_access, {}, base_desc);
    }

    // Sibling 2: sequential reduce loop accumulating into scalar acc
    auto& reduce = builder.add_reduce(
        outer.root(),
        r,
        symbolic::Lt(r, symbolic::symbol("N")),
        symbolic::integer(0),
        symbolic::add(r, symbolic::integer(1)),
        {{ReductionOperation::Add, "acc"}},
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(reduce.root());
        auto& acc_in = builder.add_access(block, "acc");
        auto& t_in = builder.add_access(block, "T");
        auto& acc_out = builder.add_access(block, "acc");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        auto idx = symbolic::add(symbolic::mul(i, symbolic::symbol("N")), m);
        builder.add_computational_memlet(block, acc_in, tk, "_in1", {}, base_desc);
        builder.add_computational_memlet(block, t_in, tk, "_in2", {idx}, pointer_type);
        builder.add_computational_memlet(block, tk, "_out", acc_out, {}, base_desc);
    }
    {
        auto& block = builder.add_block(outer.root());
        auto& acc_in = builder.add_access(block, "acc");
        auto& out = builder.add_access(block, "Out");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
        builder.add_computational_memlet(block, acc_in, tk, "in_", {}, base_desc);
        builder.add_computational_memlet(block, tk, "out_", out, {symbolic::symbol("i")}, pointer_type);
    }


    dump_sdfg(builder.subject(), "0.init");

    transformations::CUDAParallelizeNestedMap transformation(target, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    EXPECT_FALSE(transformation.can_be_applied(builder, analysis_manager));

    dump_sdfg(builder.subject(), "1.unchanged");
}

TEST(CUDANestedParallelismTransformation, SiblingAccumulationOnLocalAllowsNestedParallelism) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    builder.add_container("i", int_desc);
    builder.add_container("r", int_desc);
    builder.add_container("m", int_desc);
    builder.add_container("P", pointer_type, true); // input argument
    builder.add_container("acc", pointer_type); // transient used only inside the kernel -> privatizable local
    builder.add_container("Out", pointer_type, true); // output argument

    auto i = symbolic::symbol("i");
    auto r = symbolic::symbol("r");
    auto m = symbolic::symbol("m");

    ScheduleType outer_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(outer_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(outer_schedule, symbolic::integer(32));
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(16384)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        outer_schedule
    );

    // Sibling 1: reduce accumulating into a loop-local accumulator acc[i].
    auto& reduce = builder.add_map(
        outer.root(),
        r,
        symbolic::Lt(r, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(r, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(reduce.root());
        auto& acc_in = builder.add_access(block, "acc");
        auto& p_in = builder.add_access(block, "P");
        auto& acc_out = builder.add_access(block, "acc");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, acc_in, tk, "_in1", {i}, pointer_type);
        builder.add_computational_memlet(
            block, p_in, tk, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(32)), r)}, pointer_type
        );
        builder.add_computational_memlet(block, tk, "_out", acc_out, {i}, pointer_type);
    }

    // Sibling 2 (target): plain-store map loop.
    auto& target = builder.add_map(
        outer.root(),
        m,
        symbolic::Lt(m, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(m, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(target.root());
        auto& p_in = builder.add_access(block, "P");
        auto& out = builder.add_access(block, "Out");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
        auto idx = symbolic::add(symbolic::mul(i, symbolic::integer(32)), m);
        builder.add_computational_memlet(block, p_in, tk, "in_", {idx}, pointer_type);
        builder.add_computational_memlet(block, tk, "out_", out, {idx}, pointer_type);
    }

    transformations::CUDAParallelizeNestedMap transformation(target, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    // acc is privatized per thread, so its read-modify-write races nothing.
    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
}

TEST(CUDANestedParallelismTransformation, ParallelizedSiblingReductionAllowsNestedParallelism) {
    builder::StructuredSDFGBuilder builder("test_sdfg", FunctionType_CPU);
    auto& root = builder.subject().root();

    types::Scalar base_desc(types::PrimitiveType::Float);
    types::Pointer pointer_type(base_desc);
    types::Scalar int_desc(types::PrimitiveType::Int32);

    builder.add_container("i", int_desc);
    builder.add_container("r", int_desc);
    builder.add_container("m", int_desc);
    builder.add_container("P", pointer_type, true); // input argument
    builder.add_container("acc", pointer_type, true); // escapes, but the reduce is parallelized
    builder.add_container("Out", pointer_type, true); // output argument

    auto i = symbolic::symbol("i");
    auto r = symbolic::symbol("r");
    auto m = symbolic::symbol("m");

    ScheduleType outer_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(outer_schedule, CUDADimension::X);
    ScheduleType_CUDA::block_size(outer_schedule, symbolic::integer(32));
    auto& outer = builder.add_map(
        root,
        i,
        symbolic::Lt(i, symbolic::integer(16384)),
        symbolic::integer(0),
        symbolic::add(i, symbolic::integer(1)),
        outer_schedule
    );

    // Sibling 1: reduce that is itself parallelized (a CUDA map) - codegen maps it
    // onto its own threads, so it is not replicated by the target's new dimension.
    ScheduleType reduce_schedule = ScheduleType_CUDA::create();
    ScheduleType_CUDA::dimension(reduce_schedule, CUDADimension::Y);
    ScheduleType_CUDA::block_size(reduce_schedule, symbolic::integer(8));
    auto& reduce = builder.add_map(
        outer.root(),
        r,
        symbolic::Lt(r, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(r, symbolic::integer(1)),
        reduce_schedule
    );
    {
        auto& block = builder.add_block(reduce.root());
        auto& acc_in = builder.add_access(block, "acc");
        auto& p_in = builder.add_access(block, "P");
        auto& acc_out = builder.add_access(block, "acc");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::fp_add, "_out", {"_in1", "_in2"});
        builder.add_computational_memlet(block, acc_in, tk, "_in1", {i}, pointer_type);
        builder.add_computational_memlet(
            block, p_in, tk, "_in2", {symbolic::add(symbolic::mul(i, symbolic::integer(32)), r)}, pointer_type
        );
        builder.add_computational_memlet(block, tk, "_out", acc_out, {i}, pointer_type);
    }

    // Sibling 2 (target): plain-store map loop.
    auto& target = builder.add_map(
        outer.root(),
        m,
        symbolic::Lt(m, symbolic::integer(32)),
        symbolic::integer(0),
        symbolic::add(m, symbolic::integer(1)),
        ScheduleType_Sequential::create()
    );
    {
        auto& block = builder.add_block(target.root());
        auto& p_in = builder.add_access(block, "P");
        auto& out = builder.add_access(block, "Out");
        auto& tk = builder.add_tasklet(block, data_flow::TaskletCode::assign, "out_", {"in_"});
        auto idx = symbolic::add(symbolic::mul(i, symbolic::integer(32)), m);
        builder.add_computational_memlet(block, p_in, tk, "in_", {idx}, pointer_type);
        builder.add_computational_memlet(block, tk, "out_", out, {idx}, pointer_type);
    }

    transformations::CUDAParallelizeNestedMap transformation(target, 4);
    analysis::AnalysisManager analysis_manager(builder.subject());

    // The accumulating sibling is already parallelized, so it is not replicated.
    EXPECT_TRUE(transformation.can_be_applied(builder, analysis_manager));
}

} // namespace sdfg::cuda
