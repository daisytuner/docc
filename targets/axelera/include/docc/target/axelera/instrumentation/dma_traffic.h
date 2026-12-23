#pragma once

#include <cstdint>
#include <ostream>
#include <set>
#include <string>

#include <sdfg/data_flow/library_nodes/math/tensor/tensor_layout.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <sdfg/structured_sdfg.h>

#include "docc/target/axelera/analysis/stencils.h"

namespace docc::target::axelera::instrumentation {

using namespace sdfg;

/// Bytes the DMA moves between DDR and the AI cores, summed over all cores.
struct DmaTraffic {
    int64_t ddr_to_l1 = 0;
    int64_t l1_to_ddr = 0;
    int64_t ddr_to_imc = 0;
    int64_t streamed_in = 0; ///< datapath reads straight from DDR
    int64_t streamed_out = 0; ///< datapath writes straight to DDR
    int64_t l2_to_l1 = 0; ///< tile copies from L2, which all AI cores share; no DDR traffic
    int64_t l1_to_l2 = 0;
    int64_t riscv_in = 0; ///< copies the AI cores' RISC-V makes from DDR, such as of a selected block into L2
    int64_t riscv_out = 0; ///< and to DDR

    /// The bytes moved from and to DDR.
    int64_t total() const;
    DmaTraffic& operator+=(const DmaTraffic& other);
    /// The nonzero amounts, e.g. `32768 B DDR->L1, 512 B streamed in`.
    std::string describe() const;
};

/// The DMA traffic of an exact copy (see analysis::exact_span) between @p global and L1: its span in, and out again
/// after a store overlays it.
DmaTraffic exact_copy_traffic(const math::tensor::TensorLayout& global, const types::StorageType& storage, bool in);

/**
 * The traffic of one step of the module. A program moves what its tile copies and IMC loads move in the iterations
 * and branches that run them; a copy of @p row_results moves a PWORD per element. A datapath streams a PWORD per DDR
 * element it accesses outside its lane loops, and an element per lane inside them, except for the containers
 * @p in_registers, which row programs keep in registers (see register_values).
 */
DmaTraffic dma_traffic(
    const StructuredSDFG& sdfg,
    structured_control_flow::StructuredLoop& step,
    const std::set<std::string>& row_results = {},
    const std::set<std::string>& in_registers = {}
);

/// The traffic of the stencil program @p plan runs, as its copies move its tiles (see tiles::tile_stencil).
DmaTraffic stencil_traffic(const analysis::StencilPlan& plan);

/// Writes the module's counters of @p traffic, all its steps': `_docc_dma_bytes`, and `_docc_l2_bytes` if any moves
/// between L1 and L2, which `docc.axelera.dma_bytes` and `l2_traffic` read.
void emit_dma_counters(std::ostream& out, const DmaTraffic& traffic);

} // namespace docc::target::axelera::instrumentation
