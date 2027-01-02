#include "py_transformations.h"

#include <pybind11/stl/filesystem.h>

#include <nlohmann/json.hpp>
#include <sstream>

#include <sdfg/data_flow/access_node.h>
#include <sdfg/loops/transformations/loop_peeling.h>
#include <sdfg/loops/transformations/loop_skewing.h>
#include <sdfg/loops/transformations/loop_tiling.h>
#include <sdfg/loops/transformations/map_collapse.h>
#include <sdfg/loops/transformations/trivial_loop_elimination.h>
#include <sdfg/loops/transformations/unroll_transform.h>
#include <sdfg/loops/transformations/vectorize_transform.h>
#include <sdfg/parallelization/transformations/loop_parallelization.h>
#include <sdfg/reordering/transformations/loop_distribute.h>
#include <sdfg/reordering/transformations/loop_interchange.h>
#include <sdfg/reordering/transformations/map_fusion.h>
#include <sdfg/symbolic/symbolic.h>
#include <sdfg/targets/cuda/cuda.h>
#include <sdfg/targets/cuda/transformations/cuda_offload_transform.h>
#include <sdfg/targets/cuda/transformations/cuda_parallelize_nested_map.h>
#include <sdfg/targets/cuda/transformations/cuda_transform.h>
#include <sdfg/targets/gpu/transformations/gpu_mma_einsum_transform.h>
#include <sdfg/targets/gpu/transformations/gpu_mma_interleave.h>
#include <sdfg/targets/gpu/transformations/gpu_offload_nested_loop.h>
#include <sdfg/targets/rocm/rocm.h>
#include <sdfg/targets/rocm/rocm_arch.h>
#include <sdfg/targets/rocm/transformations/rocm_mma_transform.h>
#include <sdfg/targets/rocm/transformations/rocm_offload_transform.h>
#include <sdfg/tiles/transformations/local_storage.h>
#include <sdfg/tiles/transformations/software_pipelining.h>
#include <sdfg/tiles/transformations/overlapped_tiling.h>
#include <sdfg/tiles/transformations/tile_fusion.h>
#include <sdfg/tiles/transformations/tile_streaming_copy.h>
#include <sdfg/tiles/transformations/tile_vectorizer.h>
#include <sdfg/transformations/recorder.h>
#include <sdfg/transformations/redundant_zero_init_elimination.h>
#include <sdfg/transformations/stream_k.h>
#include <sdfg/transformations/transformation.h>
#include <sdfg/types/type.h>

#include "analysis/py_analysis.h"
#include "builder/py_structured_sdfg_builder.h"

#include <docc/target/omp/transformations/omp_transform.h>

using namespace sdfg::transformations;
using namespace sdfg::structured_control_flow;

void register_transformations(py::module& m) {
    // Base Transformation class (abstract)
    py::class_<Transformation>(m, "Transformation")
        .def_property_readonly("name", &Transformation::name, "Get the transformation name")
        .def(
            "can_be_applied",
            [](Transformation& self, PyStructuredSDFGBuilder& builder, PyAnalysisManager& analysis_manager) {
                return self.can_be_applied(builder.builder(), analysis_manager.manager());
            },
            py::arg("builder"),
            py::arg("analysis_manager"),
            "Check if this transformation can be applied"
        )
        .def(
            "apply",
            [](Transformation& self, PyStructuredSDFGBuilder& builder, PyAnalysisManager& analysis_manager) {
                self.apply(builder.builder(), analysis_manager.manager());
            },
            py::arg("builder"),
            py::arg("analysis_manager"),
            "Apply the transformation"
        )
        .def(
            "try_apply",
            [](Transformation& self, PyStructuredSDFGBuilder& builder, PyAnalysisManager& analysis_manager) {
                return self.try_apply(builder.builder(), analysis_manager.manager());
            },
            py::arg("builder"),
            py::arg("analysis_manager"),
            "Try to apply the transformation, returning True if successful"
        )
        .def(
            "to_json",
            [](const Transformation& self) {
                nlohmann::json j;
                self.to_json(j);
                return j.dump();
            },
            "Serialize the transformation to a JSON string"
        );

    // LoopTiling transformation
    py::class_<sdfg::loops::transformations::LoopTiling, Transformation>(m, "LoopTiling")
        .def(
            py::init<StructuredLoop&, size_t, bool>(),
            py::arg("loop"),
            py::arg("tile_size"),
            py::arg("simplify_bounds") = true,
            "Create a loop tiling transformation.\n\n"
            "Args:\n"
            "    loop: The loop to tile\n"
            "    tile_size: The tile size (must be > 1)\n"
            "    simplify_bounds: Drop the redundant inner bound for perfectly dividing tiles,\n"
            "        yielding a clean constant-trip tile that unrolls/vectorizes (default: True)"
        )
        .def_property_readonly(
            "inner_loop",
            &sdfg::loops::transformations::LoopTiling::inner_loop,
            py::return_value_policy::reference,
            "Get the inner (tiled) loop after apply"
        )
        .def_property_readonly(
            "outer_loop",
            &sdfg::loops::transformations::LoopTiling::outer_loop,
            py::return_value_policy::reference,
            "Get the outer (tile) loop after apply"
        )
        .def("__repr__", [](const sdfg::loops::transformations::LoopTiling& t) {
            std::ostringstream oss;
            oss << "<LoopTiling name='" << t.name() << "'>";
            return oss.str();
        });

    // LoopInterchange transformation
    py::class_<sdfg::reordering::transformations::LoopInterchange, Transformation>(m, "LoopInterchange")
        .def(
            py::init<StructuredLoop&, StructuredLoop&>(),
            py::arg("outer_loop"),
            py::arg("inner_loop"),
            "Create a loop interchange transformation.\n\n"
            "Args:\n"
            "    outer_loop: The outer loop to interchange\n"
            "    inner_loop: The inner loop to interchange"
        )
        .def("__repr__", [](const sdfg::reordering::transformations::LoopInterchange& t) {
            std::ostringstream oss;
            oss << "<LoopInterchange name='" << t.name() << "'>";
            return oss.str();
        });

    // LoopDistribute transformation
    py::class_<sdfg::reordering::transformations::LoopDistribute, Transformation>(m, "LoopDistribute")
        .def(
            py::init<StructuredLoop&>(),
            py::arg("loop"),
            "Create a loop distribution transformation.\n\n"
            "Args:\n"
            "    loop: The loop to distribute"
        )
        .def("__repr__", [](const sdfg::reordering::transformations::LoopDistribute& t) {
            std::ostringstream oss;
            oss << "<LoopDistribute name='" << t.name() << "'>";
            return oss.str();
        });

    // LoopSkewing transformation
    py::class_<sdfg::loops::transformations::LoopSkewing, Transformation>(m, "LoopSkewing")
        .def(
            py::init<StructuredLoop&, StructuredLoop&, int>(),
            py::arg("outer_loop"),
            py::arg("inner_loop"),
            py::arg("skew_factor") = 1,
            "Create a loop skewing transformation.\n\n"
            "Args:\n"
            "    outer_loop: The outer loop\n"
            "    inner_loop: The inner loop\n"
            "    skew_factor: The skewing factor (default: 1)"
        )
        .def("__repr__", [](const sdfg::loops::transformations::LoopSkewing& t) {
            std::ostringstream oss;
            oss << "<LoopSkewing name='" << t.name() << "'>";
            return oss.str();
        });

    // MapCollapse transformation
    py::class_<sdfg::loops::transformations::MapCollapse, Transformation>(m, "MapCollapse")
        .def(
            py::init<Map&, size_t>(),
            py::arg("loop"),
            py::arg("count"),
            "Create a map collapse transformation.\n\n"
            "Args:\n"
            "    loop: The outermost map of the nest to collapse\n"
            "    count: The number of maps to collapse (must be >= 2)"
        )
        .def_property_readonly(
            "collapsed_loop",
            &sdfg::loops::transformations::MapCollapse::collapsed_loop,
            py::return_value_policy::reference,
            "Get the collapsed map after apply"
        )
        .def("__repr__", [](const sdfg::loops::transformations::MapCollapse& t) {
            std::ostringstream oss;
            oss << "<MapCollapse name='" << t.name() << "'>";
            return oss.str();
        });

    // MapFusion transformation
    py::class_<sdfg::reordering::transformations::MapFusion, Transformation>(m, "MapFusion")
        .def(
            py::init<Map&, StructuredLoop&>(),
            py::arg("first_map"),
            py::arg("second_loop"),
            "Create a map fusion transformation.\n\n"
            "Args:\n"
            "    first_map: The first (producer) map\n"
            "    second_loop: The second (consumer) loop"
        )
        .def("__repr__", [](const sdfg::reordering::transformations::MapFusion& t) {
            std::ostringstream oss;
            oss << "<MapFusion name='" << t.name() << "'>";
            return oss.str();
        });

    // TileFusion transformation
    py::class_<TileFusion, Transformation>(m, "TileFusion")
        .def(
            py::init<StructuredLoop&, StructuredLoop&>(),
            py::arg("first_map"),
            py::arg("second_map"),
            "Create a tile fusion transformation.\n\n"
            "Args:\n"
            "    first_map: The first (producer) tiled map\n"
            "    second_map: The second (consumer) tiled map"
        )
        .def_property_readonly(
            "fused_loop", &TileFusion::fused_loop, py::return_value_policy::reference, "Get the fused loop after apply"
        )
        .def_property_readonly("radius", &TileFusion::radius, "Get the computed radius")
        .def("__repr__", [](const TileFusion& t) {
            std::ostringstream oss;
            oss << "<TileFusion name='" << t.name() << "'>";
            return oss.str();
        });

    // OverlappedTiling transformation
    py::class_<OverlappedTiling, Transformation>(m, "OverlappedTiling")
        .def(
            py::init<StructuredLoop&, size_t, size_t, bool>(),
            py::arg("time_loop"),
            py::arg("width"),
            py::arg("height"),
            py::arg("uniform") = false,
            "Overlapped (trapezoid) time tiling: bands of `height` time steps run as a map over tiles of `width`\n"
            "elements of the steps' outer dimension, each recomputing the halo it reads in buffers of its own.\n\n"
            "Args:\n"
            "    time_loop: The time loop over the stencil steps\n"
            "    width: Elements of the tiled dimension per tile\n"
            "    height: Time steps per band\n"
            "    uniform: Run every step of a band over the rows of its first, so that they are the same tasks"
        )
        .def_property_readonly(
            "band_loop", &OverlappedTiling::band_loop, py::return_value_policy::reference, "The loop over the bands"
        )
        .def_property_readonly(
            "tile_map", &OverlappedTiling::tile_map, py::return_value_policy::reference, "The map over a band's tiles"
        )
        .def_property_readonly("radius", &OverlappedTiling::radius, "The steps' radius per time step")
        .def("__repr__", [](const OverlappedTiling& t) {
            std::ostringstream oss;
            oss << "<OverlappedTiling name='" << t.name() << "'>";
            return oss.str();
        });

    // CUDATransform transformation (offload a top-level map to a CUDA kernel, X grid dim)
    py::class_<sdfg::cuda::CUDATransform, Transformation>(m, "CUDATransform")
        .def(
            py::init<Map&, int, bool>(),
            py::arg("map"),
            py::arg("block_size") = 32,
            py::arg("allow_dynamic_sizes") = false,
            "Create a CUDA offload transformation.\n\n"
            "Args:\n"
            "    map: The top-level map to offload to a CUDA kernel (X dimension)\n"
            "    block_size: Threads per block along X (default: 32)\n"
            "    allow_dynamic_sizes: Permit non-constant iteration counts (default: False)"
        )
        .def("__repr__", [](const sdfg::cuda::CUDATransform& t) {
            std::ostringstream oss;
            oss << "<CUDATransform name='" << t.name() << "'>";
            return oss.str();
        });

    // CUDAParallelizeNestedMap transformation (add a nested map as the next grid dim)
    py::class_<sdfg::cuda::CUDAParallelizeNestedMap, Transformation>(m, "CUDAParallelizeNestedMap")
        .def(
            py::init<Map&, size_t>(),
            py::arg("loop"),
            py::arg("block_size"),
            "Parallelize a nested map as the next CUDA grid dimension (parent X->Y, Y->Z).\n\n"
            "Args:\n"
            "    loop: The nested (sequential) map to parallelize\n"
            "    block_size: Threads per block along this dimension"
        )
        .def("__repr__", [](const sdfg::cuda::CUDAParallelizeNestedMap& t) {
            std::ostringstream oss;
            oss << "<CUDAParallelizeNestedMap name='" << t.name() << "'>";
            return oss.str();
        });

    // CUDAOffloadTransform (offload a map to a CUDA kernel at a given target level)
    py::class_<sdfg::cuda::CUDAOffloadTransform, Transformation>(m, "CUDAOffloadTransform")
        .def(
            py::init([](StructuredLoop& loop,
                        int parallel_size,
                        sdfg::gpu::TargetLevel target_level,
                        bool allow_dynamic_sizes) {
                return sdfg::cuda::CUDAOffloadTransform(
                    loop, sdfg::symbolic::integer(parallel_size), target_level, allow_dynamic_sizes
                );
            }),
            py::arg("loop"),
            py::arg("parallel_size") = 32,
            py::arg("target_level") = sdfg::gpu::TargetLevel::X_GRID,
            py::arg("allow_dynamic_sizes") = false,
            "Offload a map to a CUDA kernel dimension (produces a CUDA_Offload schedule).\n\n"
            "Args:\n"
            "    loop: The map to offload\n"
            "    parallel_size: Threads/blocks along this dimension (default: 32)\n"
            "    target_level: Grid/block/warp target level (default: X_GRID)\n"
            "    allow_dynamic_sizes: Permit non-constant iteration counts (default: False)"
        )
        .def("__repr__", [](const sdfg::cuda::CUDAOffloadTransform& t) {
            std::ostringstream oss;
            oss << "<CUDAOffloadTransform name='" << t.name() << "'>";
            return oss.str();
        });

    // CUDAOffloadNestedLoop (offload a nested loop to a further CUDA target level)
    using CUDAOffloadNestedLoop = sdfg::gpu::GPUOffloadNestedLoop<sdfg::cuda::ScheduleType_CUDA_Offload>;
    py::class_<CUDAOffloadNestedLoop, Transformation>(m, "CUDAOffloadNestedLoop")
        .def(
            py::init([](StructuredLoop& loop, sdfg::gpu::TargetLevel target_level, int parallel_size, int lanes) {
                return CUDAOffloadNestedLoop(loop, target_level, sdfg::symbolic::integer(parallel_size), lanes);
            }),
            py::arg("loop"),
            py::arg("target_level"),
            py::arg("parallel_size"),
            py::arg("lanes") = 1,
            "Offload a nested (sequential) map/reduce to a further CUDA target level.\n\n"
            "Args:\n"
            "    loop: The nested map or reduce to offload\n"
            "    target_level: Block/warp target level (must nest correctly under ancestors)\n"
            "    parallel_size: Threads along this dimension\n"
            "    lanes: 1 or the warp size (X_BLOCK only). A map shares each iteration across lanes; a reduce\n"
            "           gives every lane its own iteration and combines lane groups by warp shuffle"
        )
        .def("__repr__", [](const CUDAOffloadNestedLoop& t) {
            std::ostringstream oss;
            oss << "<CUDAOffloadNestedLoop name='" << t.name() << "'>";
            return oss.str();
        });

    // ROCMOffloadTransform (offload a map to a ROCM kernel at a given target level)
    py::class_<sdfg::rocm::ROCMOffloadTransform, Transformation>(m, "ROCMOffloadTransform")
        .def(
            py::init([](StructuredLoop& loop,
                        int parallel_size,
                        sdfg::gpu::TargetLevel target_level,
                        bool allow_dynamic_sizes) {
                return sdfg::rocm::ROCMOffloadTransform(
                    loop, sdfg::symbolic::integer(parallel_size), target_level, allow_dynamic_sizes
                );
            }),
            py::arg("loop"),
            py::arg("parallel_size") = 64,
            py::arg("target_level") = sdfg::gpu::TargetLevel::X_GRID,
            py::arg("allow_dynamic_sizes") = false,
            "Offload a map to a ROCM kernel dimension (produces a ROCM_Offload schedule).\n\n"
            "Args:\n"
            "    loop: The map to offload\n"
            "    parallel_size: Threads/blocks along this dimension (default: 64)\n"
            "    target_level: Grid/block/warp target level (default: X_GRID)\n"
            "    allow_dynamic_sizes: Permit non-constant iteration counts (default: False)"
        )
        .def("__repr__", [](const sdfg::rocm::ROCMOffloadTransform& t) {
            std::ostringstream oss;
            oss << "<ROCMOffloadTransform name='" << t.name() << "'>";
            return oss.str();
        });

    // ROCMOffloadNestedLoop (offload a nested loop to a further ROCM target level)
    using ROCMOffloadNestedLoop = sdfg::gpu::GPUOffloadNestedLoop<sdfg::rocm::ScheduleType_ROCM_Offload>;
    py::class_<ROCMOffloadNestedLoop, Transformation>(m, "ROCMOffloadNestedLoop")
        .def(
            py::init([](StructuredLoop& loop, sdfg::gpu::TargetLevel target_level, int parallel_size, int lanes) {
                return ROCMOffloadNestedLoop(loop, target_level, sdfg::symbolic::integer(parallel_size), lanes);
            }),
            py::arg("loop"),
            py::arg("target_level"),
            py::arg("parallel_size"),
            py::arg("lanes") = 1,
            "Offload a nested (sequential) map/reduce to a further ROCM target level.\n\n"
            "Args:\n"
            "    loop: The nested map or reduce to offload\n"
            "    target_level: Block/warp target level (must nest correctly under ancestors)\n"
            "    parallel_size: Threads along this dimension\n"
            "    lanes: 1 or the warp size (X_BLOCK only). A map shares each iteration across lanes; a reduce\n"
            "           gives every lane its own iteration and combines lane groups by warp shuffle"
        )
        .def("__repr__", [](const ROCMOffloadNestedLoop& t) {
            std::ostringstream oss;
            oss << "<ROCMOffloadNestedLoop name='" << t.name() << "'>";
            return oss.str();
        });

    // LoopPeeling transformation
    py::class_<sdfg::loops::transformations::LoopPeeling, Transformation>(m, "LoopPeeling")
        .def(
            py::init<StructuredLoop&, bool>(),
            py::arg("loop"),
            py::arg("predicate") = false,
            "Create a loop peeling transformation.\n\n"
            "Collects the perfectly nested chain of compound-condition loops under\n"
            "`loop`, over-approximates them to constant trip counts and shifts them\n"
            "to 0-based induction variables.\n\n"
            "Args:\n"
            "    loop: The outermost loop of the compound-condition nest\n"
            "    predicate: If True, emit the predicated (GPU register-tiling) form\n"
            "        (0-based nest + one combined body guard, no remainder); if False\n"
            "        (default), emit the hoisted then/else form (clean vectorizable\n"
            "        micro-kernel + variable-trip remainder)."
        )
        .def("__repr__", [](const sdfg::loops::transformations::LoopPeeling& t) {
            std::ostringstream oss;
            oss << "<LoopPeeling name='" << t.name() << "'>";
            return oss.str();
        });

    // TrivialLoopElimination transformation
    py::class_<sdfg::loops::transformations::TrivialLoopElimination, Transformation>(m, "TrivialLoopElimination")
        .def(
            py::init<Map&>(),
            py::arg("loop"),
            "Create a trivial loop elimination transformation.\n\n"
            "Replaces a sequential, unit-stride map with exactly one iteration by its body,\n"
            "substituting the induction variable with the map's init.\n\n"
            "Args:\n"
            "    loop: The map to eliminate"
        )
        .def("__repr__", [](const sdfg::loops::transformations::TrivialLoopElimination& t) {
            std::ostringstream oss;
            oss << "<TrivialLoopElimination name='" << t.name() << "'>";
            return oss.str();
        });

    // RedundantZeroInitElimination transformation
    py::class_<RedundantZeroInitElimination, Transformation>(m, "RedundantZeroInitElimination")
        .def(
            py::init<StructuredLoop&>(),
            py::arg("loop"),
            "Create a redundant zero-init elimination transformation.\n\n"
            "Removes a zero-initialization nest annotated as such (e.g. by the naive MatMul expansion) that is\n"
            "directly followed by a GPU MMA nest, replacing the MMA's C-fragment loads of the output by zero fills.\n\n"
            "Args:\n"
            "    loop: The outermost loop of the annotated zero-init nest"
        )
        .def("__repr__", [](const RedundantZeroInitElimination& t) {
            std::ostringstream oss;
            oss << "<RedundantZeroInitElimination name='" << t.name() << "'>";
            return oss.str();
        });

    // SoftwarePipelining transformation (cp.async double-buffer a panel loop)
    py::class_<SoftwarePipelining, Transformation>(m, "SoftwarePipelining")
        .def(
            py::init<StructuredLoop&, size_t, bool, bool, bool>(),
            py::arg("loop"),
            py::arg("stages") = 2,
            py::arg("single_operand") = false,
            py::arg("register_staged") = false,
            py::arg("double_buffered") = false,
            "Software-pipeline a sequential panel loop that cooperatively stages a\n"
            "shared-memory tile each iteration, overlapping the next panel's global\n"
            "load (via cp.async) with the current panel's compute.\n\n"
            "Args:\n"
            "    loop: The sequential panel loop (inside a GPU offload map).\n"
            "    stages: Pipeline depth (buffers); 2 is the usual sweet spot.\n"
            "    single_operand: Pipeline only the first (name-ordered) shared\n"
            "        operand and keep the rest single-buffered + synchronous. Uses\n"
            "        less shared memory, preserving occupancy when double-buffering\n"
            "        every operand would drop a block per SM.\n"
            "    register_staged: Keep one shared buffer; load the next panel into\n"
            "        registers before the current compute and store it after a barrier.\n"
            "    double_buffered: With register_staged, use two shared buffers and two\n"
            "        register sets: prefetch two panels ahead and store the next panel\n"
            "        into the other buffer during the current compute (one barrier per\n"
            "        panel). Needs a constant panel count >= 4."
        )
        .def("__repr__", [](const SoftwarePipelining& t) {
            std::ostringstream oss;
            oss << "<SoftwarePipelining name='" << t.name() << "'>";
            return oss.str();
        });

    // TileVectorizer transformation (widen cooperative copies, sync or async)
    py::class_<TileVectorizer, Transformation>(m, "TileVectorizer")
        .def(
            py::init<StructuredLoop&>(),
            py::arg("loop"),
            "Widen every cooperative shared-staging copy in a loop's subtree to the\n"
            "widest legal vector transfer, independent of how the copy was produced.\n\n"
            "Run after LocalStorage (scalar copies) and, optionally, after\n"
            "SoftwarePipelining (minimal-width cp.async): scalar copies lower to\n"
            "synchronous VectorCopy (float4/float2), existing cp.async nodes widen in\n"
            "place, and pipelined vmcnt fences are recomputed. Always safe (a no-op\n"
            "when nothing widens); composes with any copy representation.\n\n"
            "Args:\n"
            "    loop: A loop enclosing the cooperative copies to widen."
        )
        .def("__repr__", [](const TileVectorizer& t) {
            std::ostringstream oss;
            oss << "<TileVectorizer name='" << t.name() << "'>";
            return oss.str();
        });

    // TileStreamingCopy transformation (nontemporal loads for read-once per-thread copies)
    py::class_<TileStreamingCopy, Transformation>(m, "TileStreamingCopy")
        .def(
            py::init<StructuredLoop&>(),
            py::arg("loop"),
            "Load every per-thread vector copy-in in a loop's subtree whose source is\n"
            "provably read once per kernel launch with a nontemporal (streaming) hint.\n\n"
            "Run after TileVectorizer. Applicable only if such a copy exists.\n\n"
            "Args:\n"
            "    loop: A loop enclosing the copies to stream."
        )
        .def("__repr__", [](const TileStreamingCopy& t) {
            std::ostringstream oss;
            oss << "<TileStreamingCopy name='" << t.name() << "'>";
            return oss.str();
        });

    // StreamK transformation
    py::class_<StreamK, Transformation>(m, "StreamK")
        .def(
            py::init<StructuredLoop&, size_t>(),
            py::arg("grid_loop"),
            py::arg("num_blocks") = 336,
            "Stream-K work decomposition: replace a static output-tile grid with a\n"
            "FIXED persistent grid whose blocks walk equal contiguous slices of the\n"
            "flattened (tile x k-panel) space, merging partial tiles via the\n"
            "reduction's atomic add.\n\n"
            "Args:\n"
            "    grid_loop: Grid-level Map tile band containing a Reduce{Add} axis\n"
            "        as a direct child.\n"
            "    num_blocks: Fixed persistent grid size (absolute). Pick a multiple\n"
            "        of the device multiprocessor/CU count (e.g. 336 = 84*4 on an\n"
            "        RTX 5080).\n\n"
            "MMA fragment accumulators (after GpuMmaEinsumTransform) are merged through a\n"
            "static workspace by the last arriving block; only aligned splits are accepted:\n"
            "num_blocks = tiles * S with S dividing the K-panel count.\n"
        )
        .def("__repr__", [](const StreamK& t) {
            std::ostringstream oss;
            oss << "<StreamK name='" << t.name() << "'>";
            return oss.str();
        });

    // VectorizeTransform transformation
    py::class_<sdfg::loops::transformations::VectorizeTransform, Transformation>(m, "VectorizeTransform")
        .def(
            py::init<StructuredLoop&>(),
            py::arg("loop"),
            "Create a vectorize transformation.\n\n"
            "Args:\n"
            "    loop: The sequential loop to vectorize"
        )
        .def("__repr__", [](const sdfg::loops::transformations::VectorizeTransform& t) {
            std::ostringstream oss;
            oss << "<VectorizeTransform name='" << t.name() << "'>";
            return oss.str();
        });

    // UnrollTransform transformation
    py::class_<sdfg::loops::transformations::UnrollTransform, Transformation>(m, "UnrollTransform")
        .def(
            py::init<StructuredLoop&>(),
            py::arg("loop"),
            "Create an unroll transformation.\n\n"
            "Marks a constant-trip loop for full unrolling (`#pragma clang loop\n"
            "unroll(full)`), which lets the compiler scalarize register tiles.\n\n"
            "Args:\n"
            "    loop: The constant-trip loop to fully unroll"
        )
        .def("__repr__", [](const sdfg::loops::transformations::UnrollTransform& t) {
            std::ostringstream oss;
            oss << "<UnrollTransform name='" << t.name() << "'>";
            return oss.str();
        });

    // LoopParallelization transformation
    py::class_<LoopParallelization, Transformation>(m, "LoopParallelization")
        .def(
            py::init<For&>(),
            py::arg("loop"),
            "Create a For-to-Map transformation.\n\n"
            "Converts a For loop with independent iterations into a sequential Map.\n\n"
            "Args:\n"
            "    loop: The For loop to convert"
        )
        .def("__repr__", [](const LoopParallelization& t) {
            std::ostringstream oss;
            oss << "<LoopParallelization name='" << t.name() << "'>";
            return oss.str();
        });

    // OMPTransform transformation
    py::class_<docc::target::omp::OMPTransform, Transformation>(m, "OMPTransform")
        .def(
            py::init<Map&>(),
            py::arg("loop"),
            "Create an OpenMP transformation.\n\n"
            "Args:\n"
            "    loop: The sequential loop to parallelize with OpenMP"
        )
        .def("__repr__", [](const docc::target::omp::OMPTransform& t) {
            std::ostringstream oss;
            oss << "<OMPTransform name='" << t.name() << "'>";
            return oss.str();
        });

    // LocalStorage transformation (schedule-derived local buffer; direction derived)
    py::class_<LocalStorage, Transformation>(m, "LocalStorage")
        .def(
            py::init<StructuredLoop&, const sdfg::data_flow::AccessNode&, bool, bool, bool>(),
            py::arg("loop"),
            py::arg("access_node"),
            py::arg("swizzle_layout") = false,
            py::arg("lane_contiguous") = false,
            py::arg("transpose_layout") = false,
            "Create a local-storage transformation.\n\n"
            "The copy direction (in/out) and the storage space are both derived\n"
            "from the dataflow and the enclosing parallel schedule. Shared buffers\n"
            "are padded against the target's memory banks automatically.\n\n"
            "Args:\n"
            "    loop: The loop defining the localization scope\n"
            "    access_node: An access node for the container to localize\n"
            "    swizzle_layout: For a bank-conflict-free NV_Shared tile, XOR-swizzle\n"
            "        the inner index instead of padding its stride (saves shared\n"
            "        memory; the layout tensor-core ldmatrix needs). Requires a\n"
            "        power-of-two inner block; falls back to padding otherwise.\n"
            "    lane_contiguous: Lay the NV_Shared tile flat and thread-linear (slots\n"
            "        folded, no padding) via a full-block cooperative copy, as required\n"
            "        by the CDNA async global->LDS DMA (global_load_lds).\n"
            "    transpose_layout: Store a cooperative (no-slot) NV_Shared tile\n"
            "        column-major (its tile axes reversed), so consumers read it\n"
            "        transposed. A pure affine relabelling of storage."
        )
        .def_property_readonly(
            "local_container", &LocalStorage::local_container, "Name of the created local buffer (valid after apply())"
        )
        .def("__repr__", [](const LocalStorage& t) {
            std::ostringstream oss;
            oss << "<LocalStorage name='" << t.name() << "'>";
            return oss.str();
        });

    // Recorder class for recording transformation history
    py::class_<Recorder>(m, "Recorder")
        .def(py::init<>(), "Create an empty transformation recorder")
        .def(
            "apply",
            [](Recorder& self,
               Transformation& transformation,
               PyStructuredSDFGBuilder& builder,
               PyAnalysisManager& analysis_manager,
               bool skip_if_not_applicable) {
                // Delegate to the C++ ``record`` so the virtual ``enrich`` hook
                // runs: the base Recorder attaches ``loop_info`` and subclasses
                // such as EmbeddingRecorder additionally attach node embeddings.
                return self
                    .record(transformation, builder.builder(), analysis_manager.manager(), skip_if_not_applicable);
            },
            py::arg("transformation"),
            py::arg("builder"),
            py::arg("analysis_manager"),
            py::arg("skip_if_not_applicable") = false,
            "Apply a transformation and record it.\n\n"
            "Args:\n"
            "    transformation: The transformation to apply\n"
            "    builder: The SDFG builder\n"
            "    analysis_manager: The analysis manager\n"
            "    skip_if_not_applicable: If True, skip if transformation cannot be applied\n\n"
            "Returns:\n"
            "    True if the transformation was applied, False if skipped"
        )
        .def("save", &Recorder::save, py::arg("path"), "Save the recorded transformation history to a file")
        .def(
            "get_history",
            [](const Recorder& self) {
                return self.get_history().dump();
            },
            "Get the transformation history as a JSON string"
        )
        .def_property_readonly(
            "history",
            [](const Recorder& self) {
                return self.get_history().dump();
            },
            "Get the transformation history as a JSON string"
        )
        .def("__repr__", [](const Recorder& self) {
            std::ostringstream oss;
            oss << "<Recorder transformations=" << self.get_history().size() << ">";
            return oss.str();
        });

    // RocmMmaExpand transformation: expand a MatMul node into an arch-specific MMA impl.
    py::class_<sdfg::rocm::GpuMmaTransform, Transformation>(m, "GpuMmaTransform")
        .def(
            py::init([](sdfg::data_flow::LibraryNode& node, const sdfg::gpu::GpuArch* arch) {
                auto& matmul_node = sdfg::dyn_cast<sdfg::math::tensor::MatMulNode>(node);
                return new sdfg::rocm::GpuMmaTransform(matmul_node, arch);
            }),
            py::arg("node"),
            py::arg("arch"),
            py::keep_alive<1, 2>(),
            py::keep_alive<1, 3>(),
            "Create a ROCm MMA expansion transformation for a MatMul library node.\n\n"
            "Args:\n"
            "    node: The MatMul library node to expand (from block.dataflow.library_nodes)\n"
            "    arch: The target RocmArch (e.g. RocmArch.get_from_name('gfx1201'))"
        )
        .def_property_readonly(
            "expanded", &sdfg::rocm::GpuMmaTransform::expanded, "Whether the node was expanded (valid after apply())"
        )
        .def("__repr__", [](const sdfg::rocm::GpuMmaTransform&) {
            return std::string("<GpuMmaTransform name='GpuMmaTransform'>");
        });

    py::class_<sdfg::gpu::GpuMmaEinsumTransform, Transformation>(m, "GpuMmaEinsumTransform")
        // NOTE: register the modern hint-based constructor FIRST. pybind11 tries
        // overloads in registration order, so calls that pass no hints (just the
        // loop, or loop + arch) bind here instead of falling into the legacy
        // overload below (whose scalar args now have defaults too). The legacy
        // overload is only reached when its int/str arguments are supplied.
        .def(
            py::init<
                StructuredLoop&,
                const sdfg::gpu::GpuArch*,
                const sdfg::gpu::MmaBlockSize*,
                const sdfg::gpu::BlockCounts*,
                int>(),
            py::arg("outermost_mma_loop"),
            py::arg("arch") = nullptr,
            py::arg("block_size_hint") = nullptr,
            py::arg("wave_tiling_hint") = nullptr,
            py::arg("k_block_multiple") = 1,
            py::keep_alive<1, 2>(),
            py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>(),
            py::keep_alive<1, 5>(),
            "Transform Einsum to MMA implementation if possible.\n\n"
            "Args:\n"
            "    outermost_mma_loop (StructuredLoop): The outermost loop of the supposed MMA block.\n"
            "    arch (GpuArch): The GPU architecture. Infer from surrounding scopes architecture if null\n"
            "    block_size_hint (MmaBlockSize): Required MMA block size (e.g. MmaBlockSize.parse('32x32x8')). "
            "Defaults to arch-specific heuristic if null.\n"
            "    wave_tiling_hint (BlockCounts): Required wave tiling (MMA blocks per wave). Defaults to arch-specific "
            "heuristic if null.\n"
            "    k_block_multiple (int): For ragged sizes, pad the K-block loop to a multiple of this (e.g. the "
            "K-panel "
            "size in MMA blocks); padded blocks read as zeros.\n"
        )
        .def(
            py::init([](StructuredLoop& loop,
                        const sdfg::gpu::GpuArch* arch,
                        int wave_tile_m,
                        int wave_tile_n,
                        const std::string& mma_shape,
                        int k_block_multiple) {
                // Synthesise the hints from the legacy scalar arguments and hand
                // them to the owning constructor, which copies them internally.
                // No keep_alive is needed for the hints: the C++ object owns
                // them. An empty mma_shape means "use the arch default"; a
                // non-positive wave tile means "use the arch heuristic", so an
                // all-default legacy call behaves like the hint-based overload.
                std::optional<sdfg::gpu::MmaBlockSize> block_hint;
                if (!mma_shape.empty()) {
                    block_hint = sdfg::gpu::MmaBlockSize::parse_block_size(mma_shape);
                }
                std::optional<sdfg::gpu::BlockCounts> wave_tiling;
                if (wave_tile_m > 0 && wave_tile_n > 0) {
                    wave_tiling = sdfg::gpu::BlockCounts{.blocks_m = wave_tile_m, .blocks_n = wave_tile_n};
                }
                return new sdfg::gpu::GpuMmaEinsumTransform(loop, arch, block_hint, wave_tiling, k_block_multiple);
            }),
            py::arg("outermost_mma_loop"),
            py::arg("arch") = nullptr,
            py::arg("wave_tile_m") = 1,
            py::arg("wave_tile_n") = 1,
            py::arg("mma_shape") = "",
            py::arg("k_block_multiple") = 1,
            py::keep_alive<1, 2>(),
            "Transform with legacy parameters\n\n"
            "Args:\n"
            "    outermost_mma_loop (StructuredLoop): The outermost loop of the supposed MMA block.\n"
            "    arch (GpuArch): The GPU architecture. If none, infer.\n"
            "    wave_tile_m, wave_tile_n (int): MMA blocks per wave (register blocking); must divide the block tile. "
            "Non-positive uses the arch heuristic.\n"
            "    mma_shape (str): MMA atom, e.g. \"32x32x8\" (raw MFMA on CDNA); empty uses the arch default.\n"
            "    k_block_multiple (int): For ragged sizes, pad the K-block loop to a multiple of this; padded blocks "
            "read as zeros.\n"
        )
        .def_property_readonly(
            "matched", &sdfg::gpu::GpuMmaEinsumTransform::matched, "Whether the node was expanded (valid after apply())"
        )
        .def("__repr__", [](const sdfg::gpu::GpuMmaEinsumTransform&) {
            return std::string("<GpuMmaEinsumTransform name='GpuMmaEinsumTransform'>");
        });

    py::class_<sdfg::gpu::GpuMmaInterleave, Transformation>(m, "GpuMmaInterleave")
        .def(
            py::init<StructuredLoop&, size_t, size_t, size_t, size_t>(),
            py::arg("loop"),
            py::arg("global_read_spacing") = 3,
            py::arg("lds_read_position") = 1,
            py::arg("lds_reads_per_step") = 0,
            py::arg("lds_write_start") = 1,
            "Interleave the register-staged prefetch loads of a software-pipelined MMA panel loop with its\n"
            "matrix-core instructions (a PipelineScheduleNode after the k-step loop).\n\n"
            "Apply after SoftwarePipelining(register_staged=True) and TileVectorizer; double-buffered pipelines also\n"
            "interleave the next panel's LDS writes.\n\n"
            "Args:\n"
            "    loop: The steady-state panel loop.\n"
            "    global_read_spacing: MMAs between consecutive prefetch loads (shrinks if they would not fit).\n"
            "    lds_read_position: MMA of a k-step after which the next k-step's fragments are read.\n"
            "    lds_reads_per_step: LDS read instructions per k-step; 0 derives it from the fragments.\n"
            "    lds_write_start: First k-step that places the next panel's LDS writes (double-buffered pipelines).\n"
        )
        .def("__repr__", [](const sdfg::gpu::GpuMmaInterleave&) {
            return std::string("<GpuMmaInterleave name='GpuMmaInterleave'>");
        });

    // InvalidTransformationException
    py::register_exception<InvalidTransformationException>(m, "InvalidTransformationException");

    // InvalidTransformationDescriptionException
    py::register_exception<InvalidTransformationDescriptionException>(m, "InvalidTransformationDescriptionException");
}
