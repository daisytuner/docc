#include "docc/target/axelera/passes/l2_placement.h"
#include "docc/target/axelera/analysis/declarations.h"

#include <algorithm>
#include <map>
#include <vector>

#include <nlohmann/json.hpp>
#include <sdfg/data_flow/access_node.h>
#include <sdfg/data_flow/library_nodes/stdlib/malloc.h>
#include <sdfg/structured_control_flow/block.h>
#include <sdfg/structured_control_flow/map.h>

#include "docc/target/axelera/analysis/programs.h"
#include "docc/target/axelera/machine.h"
#include "docc/target/axelera/plugin.h"

namespace docc::target::axelera::passes {

bool L2PlacementPass::run_pass(builder::StructuredSDFGBuilder& builder, sdfg::analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();
    std::map<std::string, int64_t> allocated;
    auto& root = sdfg.root();
    for (size_t i = 0; i < root.size(); ++i) {
        auto block = dynamic_cast<structured_control_flow::Block*>(&root.at(i));
        if (!block) {
            continue;
        }
        for (auto* node : block->dataflow().library_nodes()) {
            auto malloc = dynamic_cast<stdlib::MallocNode*>(node);
            auto size = malloc ? sdfg::symbolic::expand(malloc->size()) : SymEngine::null;
            if (size.is_null() || !SymEngine::is_a<SymEngine::Integer>(*size)) {
                continue;
            }
            for (auto& memlet : block->dataflow().out_edges(*malloc)) {
                allocated[static_cast<const data_flow::AccessNode&>(memlet.dst()).data()] =
                    SymEngine::down_cast<const SymEngine::Integer&>(*size).as_int();
            }
        }
    }
    auto matrices = analysis::matrix_arguments(sdfg);
    auto rows = analysis::row_results(sdfg, analysis_manager);
    auto snapshots = nlohmann::json::object();
    if (auto found = sdfg.metadata().find(ARGUMENT_SNAPSHOTS); found != sdfg.metadata().end()) {
        snapshots = nlohmann::json::parse(found->second).at("sources");
    }

    // The bytes of each transient pointer or array in DDR, as the module allocates it.
    std::vector<std::pair<int64_t, std::string>> candidates;
    for (auto& name : sdfg.containers()) {
        auto declared = analysis::declaration(sdfg, name);
        auto& type = *declared;
        auto pointer = dynamic_cast<const types::Pointer*>(&type);
        auto array = dynamic_cast<const types::Array*>(&type);
        if (!sdfg.is_transient(name) || snapshots.contains(name) ||
            (!array && (!pointer || !pointer->has_pointee_type())) || type.storage_type() == StorageType_L1() ||
            type.storage_type() == StorageType_L2() || type.storage_type() == StorageType_IMC()) {
            continue;
        }
        int64_t bytes = 0;
        if (array) {
            if (!dynamic_cast<const types::Scalar*>(&array->element_type()) ||
                !SymEngine::is_a<SymEngine::Integer>(*array->num_elements())) {
                continue;
            }
            bytes = SymEngine::down_cast<const SymEngine::Integer&>(*array->num_elements()).as_int() *
                    static_cast<int64_t>(types::bit_width(type.primitive_type()) / 8);
        } else if (auto it = allocated.find(name); it != allocated.end()) {
            bytes = it->second;
        } else if (auto matrix = matrices.find(name); matrix != matrices.end()) {
            bytes = matrix->second.elements * static_cast<int64_t>(types::bit_width(type.primitive_type()) / 8);
        } else {
            continue;
        }
        if (rows.contains(name)) {
            bytes *= static_cast<int64_t>(PWORD_LANES);
        }
        candidates.emplace_back(bytes, name);
    }
    std::ranges::sort(candidates);
    int64_t used = 0;
    bool moved = false;
    auto l2 = arch(analysis_manager.options()).l2_bytes();
    for (auto& [bytes, name] : candidates) {
        if (used + bytes > l2) {
            break;
        }
        used += bytes;
        auto type = builder.declared_type(name);
        type->storage_type(StorageType_L2());
        builder.change_type(name, *type);
        moved = true;
    }
    if (moved) {
        analysis_manager.invalidate_all();
    }
    return moved;
}

} // namespace docc::target::axelera::passes
