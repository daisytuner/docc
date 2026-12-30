#pragma once

/**
 * @file concurrency_tier.h
 * @brief One tier of a machine's concurrency hierarchy.
 */

#include <cstddef>
#include <string>

namespace sdfg {
namespace scheduling {
namespace machine_model {

/**
 * @brief One tier of the concurrency hierarchy, outermost first: e.g. a CPU's cores ("device") and their vector lanes
 *        ("simd"), or a GPU's SMs or CUs ("pe"), the thread blocks they host ("group") and their warps ("subgroup").
 *
 * The tile algebra and the schedulers map parallel loops onto the tiers by name. The resources bound what one unit of
 * the tier hosts; 0 where they do not apply or are not modelled.
 */
struct ConcurrencyTier {
    std::string name;
    /// Units of the tier per unit of the enclosing one.
    size_t width = 1;
    /// Threads one unit hosts at a time: resident threads of an SM, or the most threads of a thread block.
    size_t threads = 0;
    /// Units of the next tier one unit hosts at a time, e.g. the thread blocks resident on an SM.
    size_t resident = 0;
    /// 32-bit registers one unit has: an SM's register file, or the most a thread block may allocate.
    size_t registers = 0;
    /// 32-bit registers one thread of the tier may use.
    size_t registers_per_thread = 0;
    /// Shared (scratchpad) bytes one unit has: an SM's, or the most a thread block may allocate.
    size_t shared_bytes = 0;
    /// Whether one unit accesses memory only in whole vectors of `width` elements, each starting at a multiple of
    /// `width`, such as a datapath streaming aligned PWORDs: an access at another offset reads a realigned copy.
    bool aligned = false;
};

} // namespace machine_model
} // namespace scheduling
} // namespace sdfg
