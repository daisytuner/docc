#pragma once

/**
 * @file machine_model.h
 * @brief What a machine is: its concurrency tiers, memories and contraction units.
 */

#include <cstddef>
#include <string>
#include <vector>

#include "sdfg/scheduling/machine_model/concurrency_tier.h"
#include "sdfg/scheduling/machine_model/contraction_unit.h"
#include "sdfg/scheduling/machine_model/memory.h"

namespace sdfg {
namespace scheduling {
namespace machine_model {

/**
 * @brief What a machine is, for one target: its concurrency tiers, memories and contraction units, which schedulers,
 *        tilers and targets plan for.
 *
 * It reads a v2 machine-model file and ignores what the file says beyond the topology, such as calibration or
 * metrics: how fast the machine is belongs to performance models built on top.
 */
struct MachineModel {
    /// Machine identifier, e.g. "axelera_metis".
    std::string name;
    /// The target it is modelled for, e.g. "axelera"; empty if standalone.
    std::string target;
    /// Outermost first.
    std::vector<ConcurrencyTier> concurrency;
    /// Smallest first; the traffic hierarchy's last level is DRAM.
    std::vector<Memory> memories;
    /// Bytes of a cache line or transaction sector.
    size_t cache_line_bytes = 0;
    /// Units running contractions in tiles of fixed shapes, e.g. an MVM or tensor cores; none on a plain CPU.
    std::vector<ContractionUnit> contraction_units;

    /// The scratchpad memories, in order.
    std::vector<const Memory*> scratchpads() const;

    /// Scratchpad memory by name (e.g. "shared"); nullptr if absent.
    const Memory* scratchpad(const std::string& name) const;

    /// Concurrency tier by name (e.g. "group"); nullptr if absent.
    const ConcurrencyTier* concurrency_tier(const std::string& name) const;

    /// Width of the tier @p name, 1 if absent.
    size_t width(const std::string& name) const;

    /// SIMD width: of the "simd" tier, 1 if absent.
    size_t simd_lanes() const;

    /// The multiple of elements a vector access starts at: the SIMD width if its lanes access only aligned vectors
    /// (see ConcurrencyTier::aligned), 1 otherwise.
    size_t simd_alignment() const;

    /// Contraction unit by name (e.g. "mvm"); nullptr if absent.
    const ContractionUnit* contraction_unit(const std::string& name) const;

    /// Throws std::runtime_error if a memory or contraction unit refers to an unknown tier or unit, or a contraction
    /// unit is malformed.
    void validate() const;

    /// Parses a v2 machine-model file and validates it.
    static MachineModel from_json(const std::string& json_text);

    /// The machine as a v2 machine-model file, without calibration or metrics.
    std::string to_json() const;
};

} // namespace machine_model
} // namespace scheduling
} // namespace sdfg
