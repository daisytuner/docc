#include "docc/target/axelera/analysis/row_program.h"

#include <algorithm>
#include <functional>
#include <map>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/free.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>
#include <sdfg/structured_control_flow/reduce.h>
#include <sdfg/tiles/library_nodes/tile_copy_node.h>
#include <sdfg/types/array.h>
#include <sdfg/types/pointer.h>
#include <sdfg/types/scalar.h>
#include <sdfg/visitor/for_each.h>
#include <set>
#include <stdexcept>
#include "docc/target/axelera/analysis/container_sites.h"
#include "docc/target/axelera/analysis/datapath_nest.h"
#include "docc/target/axelera/analysis/staging_copy.h"
#include "docc/target/axelera/legality/legality.h"
#include "docc/target/axelera/legality/unsupported.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::analysis {

using namespace sdfg;

namespace {

/// Registers a row program may keep: the 86 of a hand-fused RMSNorm over rows of 16 PWORDs run on Metis; alto's
/// register allocation decides how many the DPU holds.
constexpr int64_t ROW_PROGRAM_REGISTERS = 128;


structured_control_flow::StructuredLoop* lane_loop(structured_control_flow::StructuredLoop& stream) {
    if (stream.root().size() != 1 || !is_level(stream.root().at(0), Level::Lane)) {
        legality::unsupported("a pass over PWORDs that is not one lane loop", "Axelera row program");
    }
    return static_cast<structured_control_flow::StructuredLoop*>(&stream.root().at(0));
}


/// The phases of the Row loop @p row, in order.
std::vector<RowPhase> phases_of(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::StructuredLoop& row
) {
    auto& target = arch(analysis_manager.options());
    std::vector<RowPhase> phases;
    auto& body = row.root();
    for (size_t k = 0; k < body.size();) {
        auto reduce = k + 1 < body.size() ? dynamic_cast<structured_control_flow::Reduce*>(&body.at(k + 1)) : nullptr;
        if (dynamic_cast<structured_control_flow::Block*>(&body.at(k)) && reduce && is_level(*reduce, Level::Stream)) {
            auto kernel = codegen::match_reduction(sdfg, analysis_manager, *reduce, true);
            auto lanes = lane_loop(*reduce);
            auto plan = codegen::plan_datapath(sdfg, lanes->root(), target, kernel.accumulator);
            if (plan.combine != kernel.combine) {
                legality::unsupported(
                    "an accumulator update that does not match the reduction operation", "Axelera row program"
                );
            }
            phases.push_back({&row, reduce, lanes, std::move(plan), std::move(kernel)});
            k = phases.back().reduction->end;
            continue;
        }
        auto stream = dynamic_cast<structured_control_flow::StructuredLoop*>(&body.at(k));
        if (!stream || dynamic_cast<structured_control_flow::Reduce*>(stream) || !is_level(*stream, Level::Stream)) {
            legality::unsupported(
                "a row holding anything but passes over its PWORDs and reductions with their epilogues",
                "Axelera row program"
            );
        }
        auto lanes = lane_loop(*stream);
        phases.push_back({&row, stream, lanes, codegen::plan_datapath(sdfg, lanes->root(), target)});
        ++k;
    }
    return phases;
}

/// Whether @p access only allocates or frees its pointer, touching no element.
bool allocates(const data_flow::AccessNode& access) {
    auto& graph = access.get_parent();
    auto library = [](const data_flow::DataFlowNode& node) {
        return dynamic_cast<const stdlib::MallocNode*>(&node) || dynamic_cast<const stdlib::FreeNode*>(&node);
    };
    for (auto& memlet : graph.in_edges(access)) {
        if (!library(memlet.src())) {
            return false;
        }
    }
    for (auto& memlet : graph.out_edges(access)) {
        if (!library(memlet.dst())) {
            return false;
        }
    }
    return true;
}

/// Whether a block outside @p inside accesses elements of @p container, as visitor::for_each_block finds blocks: not in
/// while loops.
bool accessed_outside(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    const std::string& container,
    const std::vector<const structured_control_flow::ControlFlowNode*>& inside
) {
    bool result = std::ranges::any_of(analysis_manager.get<analysis::ContainerSites>().of(container), [&](auto& site) {
        return site.access && !site.in_while && !allocates(*site.access) && analysis::outside(site.node, inside);
    });
    return result;
}

/// Registers handed out lowest first, to be freed once their values are dead.
class RegisterFile {
    std::vector<bool> used_;

public:
    size_t allocate(size_t length) {
        for (size_t start = 0;; ++start) {
            if (start + length > used_.size()) {
                used_.resize(start + length, false);
            }
            if (std::all_of(used_.begin() + start, used_.begin() + start + length, [](bool used) {
                    return !used;
                })) {
                std::fill(used_.begin() + start, used_.begin() + start + length, true);
                return start;
            }
        }
    }

    void free(size_t start, size_t length) {
        std::fill(used_.begin() + start, used_.begin() + start + length, false);
    }

    size_t size() const {
        return used_.size();
    }
};

/// Assigns the registers of @p program (see RowRegisters) in the order the code generator takes them: per phase, the
/// feeds per row it pops, its PWORD program's registers, its output handed on or its accumulator, the feeds per PWORD
/// as its program first pops them, and its epilogue's registers.
RowRegisters assign_registers(const RowProgram& program) {
    auto& phases = program.phases;
    auto registers_of = [&](const std::string& key) -> size_t {
        return RowProgram::per_row(key) ? 1 : static_cast<size_t>(program.pwords);
    };
    // The last phase reading each value.
    std::map<std::string, size_t> last_use;
    for (size_t p = 0; p < phases.size(); ++p) {
        for (auto& key : phases[p].inputs) {
            last_use[key] = p;
        }
    }
    std::set<std::string> handed_on, produced;
    for (auto& phase : phases) {
        for (auto& key : phase.inputs) {
            if (produced.contains(key)) {
                handed_on.insert(key);
            }
        }
        produced.insert(phase.outputs.begin(), phase.outputs.end());
    }
    std::map<std::string, size_t> feed_of;
    for (size_t f = 0; f < program.feeds.size(); ++f) {
        auto& feed = program.feeds[f];
        feed_of[phases[feed.phase].inputs[feed.input]] = f;
    }

    RowRegisters result;
    RegisterFile file;
    // Each allocation's first register, length and last phase.
    struct Live {
        size_t start, length, until;
    };
    std::vector<Live> live;
    auto take = [&](size_t length, size_t until) {
        auto start = file.allocate(length);
        live.push_back({start, length, until});
        return start;
    };
    for (size_t p = 0; p < phases.size(); ++p) {
        std::erase_if(live, [&](const Live& entry) {
            if (entry.until < p) {
                file.free(entry.start, entry.length);
                return true;
            }
            return false;
        });
        auto& phase = phases[p];
        auto value = [&](const std::string& key) {
            if (!result.values.contains(key)) {
                result.values[key] = take(registers_of(key), std::max(p, last_use.contains(key) ? last_use[key] : p));
            }
        };
        for (size_t f = 0; f < program.feeds.size(); ++f) {
            auto& key = phases[program.feeds[f].phase].inputs[program.feeds[f].input];
            if (program.feeds[f].phase == p && RowProgram::per_row(key)) {
                value(key);
            }
        }
        RowPhaseRegisters own;
        own.program = take(phase.plan.num_registers, p);
        if (!phase.reduction) {
            if (handed_on.contains(phase.outputs.front())) {
                value(phase.outputs.front());
            }
        } else {
            // A store in the epilogue's register 0, the accumulator, keeps it as long as later phases read the store.
            size_t until = p;
            for (size_t s = 0; s < phase.reduction->stores.size(); ++s) {
                if (phase.reduction->stores[s].second == 0 && handed_on.contains(phase.outputs[s])) {
                    until = std::max(until, last_use[phase.outputs[s]]);
                }
            }
            own.accumulator = take(1, until);
        }
        for (auto& instruction : phase.plan.program) {
            if (!instruction.input_stream) {
                continue;
            }
            auto& key = phase.inputs[*instruction.input_stream];
            auto feed = feed_of.find(key);
            if (feed != feed_of.end() && program.feeds[feed->second].phase == p && !RowProgram::per_row(key)) {
                value(key);
            }
        }
        if (phase.reduction) {
            // The stores later phases read stay in the epilogue's registers.
            auto& kernel = *phase.reduction;
            size_t until = p;
            for (size_t s = 0; s < kernel.stores.size(); ++s) {
                if (kernel.stores[s].second != 0 && handed_on.contains(phase.outputs[s])) {
                    until = std::max(until, last_use[phase.outputs[s]]);
                }
            }
            own.epilogue = take(kernel.epilogue.num_registers, until);
            for (size_t s = 0; s < kernel.stores.size(); ++s) {
                if (handed_on.contains(phase.outputs[s])) {
                    auto r = kernel.stores[s].second;
                    result.values[phase.outputs[s]] = r == 0 ? own.accumulator : own.epilogue + r;
                }
            }
        }
        result.phases.push_back(own);
    }
    result.count = file.size();
    return result;
}

} // namespace

/// The element of the copy's source that each element of its target copies, as an offset, if the copy @p copy moves a
/// run of elements of a pointer into L1 whole.
std::optional<sdfg::symbolic::Expression> copy_shift(StructuredSDFG& sdfg, const StagingCopy& copy) {
    auto& src = copy.node->plan().src;
    auto& dst = copy.node->plan().dst;
    if (src.dims() != 1 || dst.dims() != 1 || !sdfg::symbolic::eq(sdfg::symbolic::expand(dst.offset()), sdfg::symbolic::zero()) ||
        !sdfg::symbolic::eq(sdfg::symbolic::expand(src.get_dim(0)), sdfg::symbolic::expand(dst.get_dim(0))) ||
        !sdfg::symbolic::eq(sdfg::symbolic::expand(src.get_stride(0)), sdfg::symbolic::one()) ||
        !sdfg::symbolic::eq(sdfg::symbolic::expand(dst.get_stride(0)), sdfg::symbolic::one()) ||
        !dynamic_cast<const types::Pointer*>(&sdfg.type(copy.global)) ||
        (!dynamic_cast<const types::Pointer*>(&sdfg.type(copy.local)) &&
         !dynamic_cast<const types::Array*>(&sdfg.type(copy.local)))) {
        return std::nullopt;
    }
    return sdfg::symbolic::expand(src.offset());
}

std::string RowProgram::value_key(const RowPhase& phase, const std::string& container, const sdfg::symbolic::Expression& index) {
    auto normal = sdfg::symbolic::subs(index, phase.row->indvar(), sdfg::symbolic::symbol("__row"));
    normal = sdfg::symbolic::expand(sdfg::symbolic::subs(normal, phase.lanes->indvar(), sdfg::symbolic::symbol("__lane")));
    return container + "@" + normal->__str__();
}

bool RowProgram::per_row(const std::string& key) {
    return key.find("__lane") == std::string::npos;
}

std::set<std::string> RowProgram::memory() const {
    std::set<std::string> containers;
    for (auto& feed : feeds) {
        containers.insert(phases[feed.phase].plan.inputs[feed.input].container);
    }
    auto& stored = phases[output.phase];
    containers.insert(stored.reduction ? stored.reduction->stores[*output.store].first : stored.plan.output->container);
    return containers;
}

std::map<std::string, std::pair<std::string, int64_t>> RowProgram::packed() const {
    std::map<std::string, std::pair<std::string, int64_t>> result;
    for (auto& ifd : ifds) {
        if (ifd.size() < 2) {
            continue;
        }
        auto container = [&](size_t f) -> const std::string& {
            return phases[feeds[f].phase].plan.inputs[feeds[f].input].container;
        };
        for (size_t k = 0; k < ifd.size(); ++k) {
            result[container(ifd[k])] = {container(ifd.front()), static_cast<int64_t>(k) * pwords};
        }
    }
    return result;
}

RowProgram row_program(
    StructuredSDFG& sdfg,
    sdfg::analysis::AnalysisManager& analysis_manager,
    structured_control_flow::Sequence& body,
    size_t begin,
    size_t end
) {
    RowProgram program;
    std::vector<size_t> rows;
    for (size_t k = begin; k < end; ++k) {
        if (is_level(body.at(k), Level::Row)) {
            rows.push_back(k);
        } else if (!staging_copy(body.at(k))) {
            legality::unsupported("anything but tile copies between rows", "Axelera row program");
        }
    }
    if (rows.empty() || rows.front() != begin || rows.back() + 1 != end) {
        legality::unsupported("a program that does not start and end with rows", "Axelera row program");
    }
    auto& first = static_cast<structured_control_flow::StructuredLoop&>(body.at(begin));
    auto count = sdfg::symbolic::constant(first.num_iterations());
    // The phases of each loop, and the position of the loop each phase is in.
    std::vector<size_t> position;
    for (auto k : rows) {
        auto& row = static_cast<structured_control_flow::StructuredLoop&>(body.at(k));
        if (!count || sdfg::symbolic::constant(row.num_iterations()) != count || !sdfg::symbolic::eq(row.init(), first.init()) ||
            !sdfg::symbolic::eq(row.stride(), first.stride())) {
            legality::unsupported("rows of loops over different rows", "Axelera row program");
        }
        for (auto& phase : phases_of(sdfg, analysis_manager, row)) {
            auto pwords = sdfg::symbolic::constant(phase.stream->num_iterations());
            if (!pwords || (program.pwords != 0 && *pwords != program.pwords)) {
                legality::unsupported("passes over rows of different PWORDs", "Axelera row program");
            }
            program.pwords = *pwords;
            program.phases.push_back(std::move(phase));
            position.push_back(k);
        }
    }

    // Copies into L1 of values a phase before computes forward them; the others must be independent of the rows.
    std::map<std::string, std::pair<std::string, sdfg::symbolic::Expression>> aliases;
    std::vector<const structured_control_flow::ControlFlowNode*> inside;
    for (auto k : rows) {
        inside.push_back(&body.at(k));
    }
    auto written_before = [&](size_t k, const std::string& container) {
        for (size_t p = 0; p < program.phases.size() && position[p] < k; ++p) {
            std::set<std::string> written;
            visitor::for_each_block(program.phases[p].row->root(), [&](structured_control_flow::Block& block) {
                for (auto& memlet : block.dataflow().edges()) {
                    if (auto access = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst())) {
                        written.insert(access->data());
                    }
                }
            });
            if (written.contains(container)) {
                return true;
            }
        }
        return false;
    };
    auto accessed_before = [&](size_t k, const std::string& container) {
        bool accessed = false;
        for (auto r : rows) {
            if (r < k) {
                visitor::for_each_block(body.at(r), [&](structured_control_flow::Block& block) {
                    for (auto* access : block.dataflow().data_nodes()) {
                        accessed |= access->data() == container;
                    }
                });
            }
        }
        return accessed;
    };
    for (size_t k = begin; k < end; ++k) {
        auto copy = staging_copy(body.at(k));
        if (!copy) {
            continue;
        }
        bool in = copy->node->direction() == sdfg::tiles::CopyDirection::In;
        if (in && written_before(k, copy->global)) {
            auto shift = copy_shift(sdfg, *copy);
            if (!shift || accessed_before(k, copy->local)) {
                legality::unsupported(
                    "copying a value the rows compute other than as a run of elements", "Axelera row program"
                );
            }
            aliases[copy->local] = {copy->global, *shift};
            program.forwarded.push_back(k);
            inside.push_back(&body.at(k));
        } else if (in && !accessed_before(k, copy->local)) {
            program.hoisted.push_back(k);
        } else {
            legality::unsupported("a copy between rows that depends on the rows before it", "Axelera row program");
        }
    }
    for (auto& [local, global] : aliases) {
        if (accessed_outside(sdfg, analysis_manager, local, inside)) {
            legality::unsupported("forwarding " + local + ", which is read elsewhere too,", "Axelera row program");
        }
    }
    auto alias = [&](const std::string& container) {
        auto known = aliases.find(container);
        return known == aliases.end() ? container : known->second.first;
    };
    auto key_of = [&](const RowPhase& phase, const std::string& container, const sdfg::symbolic::Expression& index) {
        auto known = aliases.find(container);
        if (known == aliases.end()) {
            return RowProgram::value_key(phase, container, index);
        }
        return RowProgram::value_key(phase, known->second.first, sdfg::symbolic::add(known->second.second, index));
    };

    // Each value a phase reads comes from an earlier phase, or from memory, fed through an IFD at its first use.
    std::set<std::string> produced, fed, written;
    std::map<std::string, std::vector<std::pair<size_t, std::optional<size_t>>>> writers;
    for (size_t p = 0; p < program.phases.size(); ++p) {
        auto& phase = program.phases[p];
        for (size_t k = 0; k < phase.plan.inputs.size(); ++k) {
            auto& input = phase.plan.inputs[k];
            auto key = key_of(phase, input.container, input.index);
            phase.inputs.push_back(key);
            if (produced.contains(key) || fed.contains(key)) {
                continue;
            }
            if (written.contains(alias(input.container))) {
                legality::unsupported(
                    "reading " + input.container + " other than where the row computes it", "Axelera row program"
                );
            }
            fed.insert(key);
            program.feeds.push_back({p, k});
        }
        auto produce = [&](const std::string& container,
                           const sdfg::symbolic::Expression& index,
                           std::optional<size_t> store) {
            auto key = key_of(phase, container, index);
            phase.outputs.push_back(key);
            if (fed.contains(key)) {
                legality::
                    unsupported("writing " + container + ", which the row reads from memory,", "Axelera row program");
            }
            produced.insert(key);
            written.insert(alias(container));
            writers[alias(container)].push_back({p, store});
        };
        if (phase.reduction) {
            for (size_t s = 0; s < phase.reduction->stores.size(); ++s) {
                produce(phase.reduction->stores[s].first, phase.reduction->element, s);
            }
        } else {
            produce(phase.plan.output->container, phase.plan.output->index, std::nullopt);
        }
    }
    // Values every row reads alike, each whole and in a phase of its own, share an IFD when the two would not do:
    // one stream reads them from one buffer in the order the phases pop them.
    auto packable = [&](const RowFeed& feed) {
        auto& phase = program.phases[feed.phase];
        auto& container = phase.plan.inputs[feed.input].container;
        auto array = dynamic_cast<const types::Array*>(&sdfg.type(container));
        if (aliases.contains(container) || phase.inputs[feed.input] != container + "@__lane" || !array ||
            array->storage_type() != StorageType_L1() || !dynamic_cast<const types::Scalar*>(&array->element_type()) ||
            sdfg::symbolic::constant(array->num_elements()) != program.pwords * static_cast<int64_t>(PWORD_LANES)) {
            return false;
        }
        // Its buffer holds nothing else: only copies into it fill it, and only these rows read it.
        auto& sites = analysis_manager.get<analysis::ContainerSites>().of(container);
        return std::ranges::all_of(sites, [&](auto& site) {
            if (!analysis::outside(site.node, inside)) {
                return true;
            }
            auto copy = site.access ? staging_copy(const_cast<structured_control_flow::ControlFlowNode&>(*site.node))
                                    : std::nullopt;
            return copy && copy->node->direction() == sdfg::tiles::CopyDirection::In && copy->local == container;
        });
    };
    std::vector<size_t> packed;
    for (size_t f = 0; f < program.feeds.size(); ++f) {
        auto element = [&](size_t g) {
            return program.phases[program.feeds[g].phase].plan.inputs[program.feeds[g].input].element;
        };
        bool alone = program.feeds.size() <= 2 || !packable(program.feeds[f]) ||
                     std::ranges::any_of(packed, [&](size_t other) {
                         return program.feeds[other].phase == program.feeds[f].phase || element(other) != element(f);
                     });
        if (alone) {
            program.ifds.push_back({f});
            continue;
        }
        if (packed.empty()) {
            program.ifds.push_back({});
        }
        packed.push_back(f);
    }
    for (auto& ifd : program.ifds) {
        if (ifd.empty()) {
            ifd = packed;
        }
    }
    // Two IFD blocks on one feeder, which alto accepts as streams it delivers in turn, lose the device on Metis.
    if (program.ifds.size() > 2) {
        legality::unsupported(
            "feeding " + std::to_string(program.feeds.size()) + " values to a row, more than its two IFDs,",
            "Axelera row program"
        );
    }
    program.registers = assign_registers(program);
    if (static_cast<int64_t>(program.registers.count) > ROW_PROGRAM_REGISTERS) {
        legality::unsupported("a row of " + std::to_string(program.registers.count) + " registers", "Axelera row program");
    }

    // The ODR stores the one value read elsewhere.
    std::vector<std::string> kept;
    for (auto& [container, phases] : writers) {
        if (!sdfg.is_transient(container) || accessed_outside(sdfg, analysis_manager, container, inside)) {
            kept.push_back(container);
        }
    }
    if (kept.empty()) {
        legality::unsupported("a row storing nothing read elsewhere", "Axelera row program");
    }
    if (kept.size() > 1) {
        throw StoresSeveral(
            "Axelera row program: storing both " + kept[0] + " and " + kept[1] +
            ", which are read elsewhere, is not supported"
        );
    }
    auto& stores = writers.at(kept.front());
    if (stores.size() != 1) {
        legality::unsupported("storing " + kept.front() + " in several phases", "Axelera row program");
    }
    program.output = {stores.front().first, stores.front().second};
    return program;
}

std::set<std::string> register_values(StructuredSDFG& sdfg, sdfg::analysis::AnalysisManager& analysis_manager) {
    std::set<std::string> values;
    std::function<void(structured_control_flow::Sequence&)> visit = [&](structured_control_flow::Sequence& sequence) {
        for (size_t k = 0; k < sequence.size(); ++k) {
            auto& child = sequence.at(k);
            auto map = dynamic_cast<structured_control_flow::Map*>(&child);
            if (map && is_level(*map, Level::Row) && map->root().size() > 1 && !analysis::nested_reduction(*map)) {
                try {
                    auto memory = row_program(sdfg, analysis_manager, sequence, k, k + 1).memory();
                    visitor::for_each_block(map->root(), [&](structured_control_flow::Block& block) {
                        for (auto* access : block.dataflow().data_nodes()) {
                            if (!memory.contains(access->data())) {
                                values.insert(access->data());
                            }
                        }
                    });
                    continue;
                } catch (const std::runtime_error&) {
                    // Not a row program.
                }
            }
            if (auto loop = dynamic_cast<structured_control_flow::StructuredLoop*>(&child)) {
                visit(loop->root());
            } else if (auto nested = dynamic_cast<structured_control_flow::Sequence*>(&child)) {
                visit(*nested);
            }
        }
    };
    visit(sdfg.root());
    return values;
}

} // namespace docc::target::axelera::analysis
