#pragma once

#include <map>
#include <optional>
#include <sdfg/analysis/analysis.h>
#include <sdfg/builder/structured_sdfg_builder.h>
#include <sdfg/passes/pass.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>
#include <set>
#include <string>
#include <vector>
#include "docc/target/axelera/analysis/staging_copy.h"
#include "docc/target/axelera/codegen/datapath.h"

namespace docc::target::axelera::analysis {

using namespace sdfg;

/// Rows that store several values read elsewhere: unlike the other reasons rows do not form a row program, more rows
/// after them may read the others, which then stay in registers.
struct StoresSeveral : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// The element of the copy's source that each element of its target copies, as an offset, if the copy @p copy moves a
/// run of elements of a pointer into L1 whole.
std::optional<sdfg::symbolic::Expression> copy_shift(StructuredSDFG& sdfg, const StagingCopy& copy);

/// A pass of a row program over the PWORDs of a row: a map computing a PWORD of results from each PWORD, or a
/// reduction folding them, whose epilogue computes values per row.
struct RowPhase {
    /// The Row loop holding the phase and its Stream loop over PWORDs, a Reduce for a reduction.
    structured_control_flow::StructuredLoop* row;
    structured_control_flow::StructuredLoop* stream;
    structured_control_flow::StructuredLoop* lanes;
    /// The program per PWORD; for a reduction, the value it folds.
    codegen::DatapathPlan plan;
    std::optional<codegen::ReductionKernel> reduction;
    /// The value each input of the plan reads (see RowProgram::value_key), and that its output or each of the
    /// reduction's stores writes.
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

/// A phase's input that the program reads from memory through an IFD of its own, at its first use; later uses take
/// its registers.
struct RowFeed {
    size_t phase;
    size_t input;
};

/// The one value the program stores, through the ODR: a phase's output or a store of its reduction (@ref store).
struct RowStore {
    size_t phase;
    std::optional<size_t> store;
};

/// Where a phase keeps the registers it needs while it runs: its PWORD program's, and for a reduction the accumulator
/// and the epilogue's (whose register r > 0 is at epilogue + r; register 0 is the accumulator).
struct RowPhaseRegisters {
    size_t program = 0;
    size_t accumulator = 0;
    size_t epilogue = 0;
};

/**
 * The DPU registers of a row program. Phases run one after another, each over all PWORDs of the row, so a value
 * needs its registers from the phase that pops or computes it to the last phase that reads it, and a phase's own
 * registers only while it runs: registers whose values are dead are reused, lowest first.
 */
struct RowRegisters {
    /// The first register of each value fed from memory or handed on to a later phase, or its register if per row.
    std::map<std::string, size_t> values;
    std::vector<RowPhaseRegisters> phases;
    /// Registers the program uses: one more than the highest.
    size_t count = 0;
};

struct RowProgram {
    std::vector<RowPhase> phases;
    /// PWORDs per row, the same for every phase.
    int64_t pwords = 0;
    std::vector<RowFeed> feeds;
    RowStore output;
    /// Positions of tile copies between the loops: those into L1 of values the program computes, whose reads take
    /// those values instead, and the others, which run before the program.
    std::vector<size_t> forwarded;
    std::vector<size_t> hoisted;
    RowRegisters registers;
    /**
     * The feeds each of the program's IFDs streams, at most two IFDs: one feed each, or several values every row
     * reads alike, whole and each in a phase of its own. Those an IFD streams packed: they lie one after another in
     * the buffer of the first (see packed()), in the order of their phases, which the program pops them in, so that
     * one stream reads them all; a feeder delivering several streams would deliver them in turn.
     */
    std::vector<std::vector<size_t>> ifds;

    /// The key of the elements of @p container at @p index in @p phase: the same in any phase reading or writing
    /// them, with its row and lane counters standing for any row's and lane's; a value per row uses no lane.
    static std::string value_key(const RowPhase& phase, const std::string& container, const sdfg::symbolic::Expression& index);
    static bool per_row(const std::string& key);

    /// The containers the program accesses in memory: those it feeds from and the one it stores.
    std::set<std::string> memory() const;

    /// The container of each feed an IFD streams packed, with the PWORD at which it starts in the buffer of the IFD's
    /// first, which holds them all (see ifds).
    std::map<std::string, std::pair<std::string, int64_t>> packed() const;
};

/**
 * The row program the children [@p begin, @p end) of @p body form: Row loops over the same rows whose phases run
 * one datapath per row, possibly with tile copies between them. Values a phase computes reach later phases in
 * registers, and no longer go to memory unless read outside (by anything but these loops and the copies forwarded),
 * which exactly one value may be. Values read from memory feed the program through its two IFDs, one each, or
 * packed (see RowProgram::ifds).
 * @throws std::runtime_error naming why they do not
 */
RowProgram row_program(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body,
    size_t begin,
    size_t end
);

/// The containers the row programs of @p sdfg keep in registers only: what their Row loops access but neither feed
/// from memory nor store.
std::set<std::string> register_values(StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager);

} // namespace docc::target::axelera::analysis
