#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>

#include <sdfg/codegen/code_generator.h>
#include <sdfg/options.h>
#include <sdfg/structured_control_flow/for.h>
#include <sdfg/structured_control_flow/sequence.h>
#include <sdfg/structured_control_flow/structured_loop.h>

#include "docc/target/axelera/codegen/language_extension.h"
#include "docc/target/axelera/codegen/program_emitter.h"
#include "docc/target/axelera/instrumentation/dma_traffic.h"
#include "docc/target/axelera/legality/legality.h"

namespace docc::target::axelera::codegen {

using namespace sdfg;

/// A nest of maps storing one value into `rows` runs of `count` consecutive elements, `row_stride` apart from
/// `offset` (`x[0, :] = c`, `p[1:N-1, 0] = 0.0`): its value is a constant or a scalar container.
/// `count` assignments `target[to + k * to_step] = source[from + k * from_step]` between arrays (or from a loaded
/// scalar's uniform), at offsets fixed when compiling, which the RISC-V copies element by element converting types.
struct ElementCopy {
    std::string source;
    int64_t from;
    int64_t from_step;
    std::string target;
    int64_t to;
    int64_t to_step;
    int64_t count;
};

/// An ArgMax or ArgSort node the AI cores' RISC-V runs (see passes::LibraryNodeMappingPass): Y = arg(X) along `axis` of
/// X's `shape`.
struct ArgStep {
    bool sort;
    std::string input;
    std::string output;
    std::vector<int64_t> shape;
    int64_t axis;
};

struct Fill {
    std::string target;
    std::optional<double> constant;
    std::string scalar;
    int64_t offset = 0;
    int64_t rows = 1;
    int64_t row_stride = 0;
    int64_t count = 0;
};

/**
 * Generates an AxScript module: an `@A.ir_module` class named after the SDFG whose `main` takes the read buffers
 * and returns the written ones through `A.output`. Only scheduled datapath loops may appear at the top level, and
 * sequential loops around them, whose body the AI cores replay (see emit_loop_marker); the
 * arrays and reduction results they pass each other live in DDR buffers of the module. Float scalar inputs use
 * uniform PWORD buffers. Initial reads of subsequently overwritten arguments use private input buffers, with
 * metadata preserving the public argument order. Outputs read after a write are initialized from their input
 * buffers so that later reads see updates while untouched elements retain their initial values.
 */
class AxScriptCodeGenerator : public sdfg::codegen::CodeGenerator {
private:
    struct Buffer {
        std::string name;
        int64_t elements;
        bool is_output;
        /// Elements per row of a matrix buffer; 0 for a flat one.
        int64_t row_length = 0;
        types::PrimitiveType element = types::PrimitiveType::Float;
        /// Allocated by the module rather than passed in or returned.
        bool transient = false;
        /// In L2, which all AI cores share, rather than DDR.
        bool in_l2 = false;
        /// Other row lengths programs access it in, each a view of it (see @ref BufferShape::views).
        std::vector<int64_t> views = {};
        /// Rows of the tiles of a constant argument stored tile after tile (see tile_constants), else 0.
        int64_t tile_rows = 0;
        /// Elements per row of those tiles.
        int64_t tile_length = 0;

        int64_t pwords() const;
        /// The PWORD shape AxScript declares, e.g. "(8,)" or "(128, 2)".
        std::string shape() const;
    };

    AxScriptLanguageExtension language_extension_;
    /// Datapath loops, AI-core programs, transposing copies and sequential loops, in program order.
    std::vector<structured_control_flow::ControlFlowNode*> datapaths_;
    /// The steps of each sequential loop's body, in program order, and its trip count.
    std::map<const structured_control_flow::For*, std::vector<structured_control_flow::ControlFlowNode*>> loop_bodies_;
    std::map<const structured_control_flow::StructuredLoop*, legality::TripCount> loop_trips_;
    /// Sequential loops emitted so far, each identified by its index in the markers around its body.
    int64_t loops_ = 0;

    /// @p source with the count of the module's loops for its placeholder @LOOPS@, which sizes the cores' arrays of
    /// trips (their code memory is small).
    std::string with_loops(const char* source) const;
    /// The numbers of the loops inside programs, which every core's region marks, per loop and emission of it: a loop
    /// inside another one the region emits several times (peeled, or in runs) is marked anew each time.
    std::map<std::pair<const structured_control_flow::StructuredLoop*, int64_t>, int64_t> loop_numbers_;
    /// Per loop and core, how often the core's region began it.
    std::map<std::pair<const structured_control_flow::StructuredLoop*, int64_t>, int64_t> loop_emissions_;
    std::vector<Buffer> buffers_;
    std::vector<std::string> argument_order_;
    std::map<std::string, std::string> input_sources_;
    std::set<std::string> initialized_outputs_;
    std::set<std::string> reduction_results_;
    /// Scalars loaded from array elements (see emit_scalar_load), which datapaths read as uniform buffers.
    std::set<std::string> loaded_scalars_;
    /// The counters of sequential loops, which, like loaded scalars, select the elements loads and copies read.
    std::set<std::string> counters_;
    /// The counter of each sequential loop being emitted: its loop's index, start and stride.
    struct Counter {
        int64_t loop;
        sdfg::symbolic::Expression init;
        sdfg::symbolic::Expression stride;
    };
    std::map<std::string, Counter> active_counters_;
    /// Whether the module fills elements on the RISC-V, whose C function it registers.
    bool uses_fills_ = false;
    /// Whether the module's C functions report into a status output (see REPORT_SOURCE).
    bool checks_status_ = false;
    /// Loaded scalars whose loads the module has emitted so far, in program order.
    std::set<std::string> emitted_loads_;
    /// Arrays indexed copies read, at offsets only known at run time.
    std::set<std::string> indexed_sources_;
    /// Transients the cores read tile by tile straight from a selected block of a constant (see DirectGather).
    std::map<std::string, DirectGather> direct_gathers_;
    /// A block an indexed store writes into a state argument, at `constant + scale * selector[selector_offset]`, the
    /// selector being an input the host passes; the module also returns the block at `row` in its state rows output.
    struct StateUpdate {
        const structured_control_flow::Block* block;
        std::string source;
        int64_t block_offset;
        int64_t elements;
        int64_t constant;
        int64_t scale;
        std::string selector;
        int64_t selector_offset;
        int64_t row;
    };
    /// Arguments the module reads and updates only by indexed stores, which stay on the device across calls (see
    /// find_state_arguments), with their updates in program order.
    std::map<std::string, std::vector<StateUpdate>> state_updates_;
    /// State arguments whose stores the host never reads back (axelera::DEVICE_STATE): no updates, no rows.
    std::set<std::string> device_state_;
    /// Arrays reductions per row store, one PWORD per element.
    std::set<std::string> row_results_;
    /// What row programs keep in registers only, which no DMA moves.
    std::set<std::string> register_values_;
    int64_t num_cores_ = 1;
    bool uses_operators_ = false;
    /// Whether the module runs sequential loops, whose C functions it registers.
    bool uses_loops_ = false;
    /// Whether the module loads scalars from array elements, whose C function it registers.
    bool uses_scalar_loads_ = false;
    /// Whether the module copies blocks at offsets data selects, whose C function it registers.
    bool uses_indexed_copies_ = false;
    bool uses_indexed_stores_ = false;
    bool uses_args_ = false;
    bool uses_element_copies_ = false;
    bool uses_row_spreads_ = false;
    bool uses_lane_gathers_ = false;
    /// The selections of the lane gathers, each a source row length and the source lane of each target lane.
    std::vector<std::pair<int64_t, std::vector<int64_t>>> gathers_;
    instrumentation::DmaTraffic dma_;

    /// Rejects, with the reason, loops of @p sequence (and the bodies of its sequential loops) that cannot run on
    /// Axelera: unscheduled maps and reductions, and sequential loops whose body cannot be replayed.
    void check_loops(structured_control_flow::Sequence& sequence);
    /// Rejects the steps of an AI-core program the scheduler's realize staged that do not run on datapaths, with the
    /// reason.
    void check_program_steps(structured_control_flow::Sequence& sequence);
    /// Checks that the function body consists of datapath loops only, with reductions' init and store blocks.
    void collect_datapaths();
    /// The steps of @p sequence into @p steps, the body of a sequential loop into @ref loop_bodies_; see
    /// collect_datapaths.
    void collect_steps(
        structured_control_flow::Sequence& sequence, std::vector<structured_control_flow::ControlFlowNode*>& steps
    );
    void split_readwrite_arguments();
    void find_state_arguments();
    /// The output returning the blocks the module stores into the state argument @p name.
    static std::string state_rows(const std::string& name);

    void collect_buffers();
    /**
     * Stores constant arguments tile after tile where every access reads one shape of whole tiles into L1: a DMA moves
     * a tile then as one contiguous block rather than as a transfer per row, which costs about as much per row as it
     * moves in a KiB. The host reorders the argument once, as it uploads it (see _docc_tile_layouts).
     */
    void tile_constants();

    /// One step, accounting for its DMA traffic; a sequential loop's body between its markers (see emit_loop_marker).
    /// Emits @p block if it is one copy between buffers in DDR (a TensorCopyNode), as a DMA; false otherwise.
    bool emit_ddr_copy(sdfg::codegen::PrettyPrinter& datapaths, structured_control_flow::Block& block);

    void emit_step(
        sdfg::codegen::PrettyPrinter& out,
        structured_control_flow::ControlFlowNode* step,
        std::optional<LocalBuffers>& locals
    );
    /**
     * A call, on every core, of the module's C function that runs a sequential loop: the body runs once where the
     * stream emits it, between the begin marker (@p kind 0) and the end marker (@p kind 1), whose function then finds
     * the body's tasks in the core's task stream and runs them once less than @p trips. Every iteration is the same
     * tasks, so this computes what unrolling the loop would. A trip count of an argument is read at run time; the host
     * checks that it is at least one (see `_docc_trip_counts`).
     */
    /// A scalar loaded from an array element: core 0's RISC-V reads the element and broadcasts it, as a float, into
    /// the lanes of the scalar's uniform buffer, which the other cores wait for.
    void emit_scalar_load(sdfg::codegen::PrettyPrinter& out, structured_control_flow::Block& block);
    void emit_arg(sdfg::codegen::PrettyPrinter& out, const ArgStep& arg);
    void emit_element_copies(sdfg::codegen::PrettyPrinter& out, const std::vector<ElementCopy>& copies);
    /// An element offset into @p source as a loaded scalar and a replayed loop's counter select it:
    /// `constant + scale * scalar + loop_scale * trip`, see SELECTED_OFFSET_SOURCE.
    struct SelectedOffset {
        std::string scalar; ///< empty if none selects
        int64_t constant;
        int64_t scale;
        int64_t loop; ///< -1 if no loop's counter selects
        int64_t loop_scale;
        int64_t limit; ///< the source's elements
    };
    SelectedOffset selected_offset(const std::string& source, const sdfg::symbolic::Expression& offset) const;
    /// A call on core 0 of the C @p function on @p source and @p target, at the element @p offset that a loaded
    /// scalar and a replayed loop's counter may select, then the arguments @p extra; see SELECTED_OFFSET_SOURCE.
    void emit_selected_call(
        sdfg::codegen::PrettyPrinter& out,
        const std::string& function,
        const std::string& source,
        const std::string& target,
        const sdfg::symbolic::Expression& offset,
        const std::string& extra
    );
    /// A fill no datapath runs (see fill_nest), stored by core 0's RISC-V.
    void emit_fill(sdfg::codegen::PrettyPrinter& out, const Fill& fill);
    /// Loaded scalars and counters, which select elements.
    std::set<std::string> selectors() const;
    void emit_loop_marker(
        sdfg::codegen::PrettyPrinter& out, int64_t loop, int64_t kind, const legality::TripCount& trips
    ) const;
    /// The marker of emit_loop_marker for @p core, inside its region.
    void emit_core_loop_marker(
        sdfg::codegen::PrettyPrinter& out, int64_t loop, int64_t kind, const legality::TripCount& trips, int64_t core
    ) const;

    /// A transposing tensor copy as a DWPU vector transpose, split over the AI cores.
    void emit_transpose(sdfg::codegen::PrettyPrinter& out, structured_control_flow::Block& block) const;
    /// A library_nodes::LaneGatherNode as alto's core.swizzle against a one-hot selection, which the module defines.
    void emit_gather(sdfg::codegen::PrettyPrinter& out, structured_control_flow::Block& block);

    /// A barrier of all the module's cores after a step that ran on @p step_cores of them (0 outside any core region),
    /// unless it ran on all, whose own barrier orders it.
    void sync_after(sdfg::codegen::PrettyPrinter& out, int64_t step_cores) const;

    std::string buffer_type(const Buffer& buffer) const;

public:
    AxScriptCodeGenerator(
        StructuredSDFG& sdfg,
        sdfg::analysis::AnalysisManager& analysis_manager,
        sdfg::codegen::InstrumentationPlan& instrumentation_plan,
        sdfg::codegen::ArgCapturePlan& arg_capture_plan,
        std::shared_ptr<sdfg::codegen::CodeSnippetFactory> library_snippet_factory =
            std::make_shared<sdfg::codegen::CodeSnippetFactory>(),
        const std::string& externals_prefix = ""
    );

    bool generate() override;

    std::string function_definition() override;

    /// AxScript has no headers; nothing is emitted.
    bool emit_header(sdfg::codegen::PrettyPrinter& out) override;

    bool emit_main_source(std::ostream& out, const std::filesystem::path& header_path) override;

    /// Writes the module to @p source_path; @p header_path is ignored.
    bool as_source(const std::filesystem::path& header_path, const std::filesystem::path& source_path) override;

    void append_function_source(std::ostream& ofs_source) override;
};

/// The AxScript module of @p sdfg, scheduled for the axelera target.
std::string generate_axscript(StructuredSDFG& sdfg, const Options& options);

} // namespace docc::target::axelera::codegen
