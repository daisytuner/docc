#pragma once

/**
 * @file memory.h
 * @brief A memory of a machine, from the registers to DRAM.
 */

#include <cstddef>
#include <string>

namespace sdfg {
namespace scheduling {
namespace machine_model {

/**
 * @brief A memory of the processor, from the registers to DRAM.
 *
 * A memory is a @ref level of the traffic hierarchy the cache and runtime models follow (ordered smallest first, DRAM
 * last), a @ref scratchpad tier schedulers and tilers stage tiles in, or both, as a CPU's L1 is. How fast it is
 * belongs to a performance model, not the topology.
 */
struct Memory {
    std::string name;
    /// Bytes software may use of it; 0 if unbounded, as DRAM.
    size_t size_bytes = 0;
    /// The concurrency tier whose units each own a copy (e.g. "device" for a core's L1); empty if all units share one.
    std::string owner;
    /// Part of the traffic hierarchy, a cache level or DRAM.
    bool level = false;
    /// A tier schedulers and tilers stage tiles in.
    bool scratchpad = false;
    /// The contraction unit that alone keeps operands in it, e.g. the MVM its weights in an IMC; empty if it holds any
    /// data. A dedicated memory is no tier of the general hierarchy (see levels_of).
    std::string dedicated;
    /// What each contiguous run moved into or out of it costs on top of its bytes, in bytes moved in that time, e.g.
    /// the setup of a DMA; 0 if a run costs only its bytes.
    size_t transfer_overhead_bytes = 0;
};

} // namespace machine_model
} // namespace scheduling
} // namespace sdfg
