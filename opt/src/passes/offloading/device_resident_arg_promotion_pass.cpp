#include "sdfg/passes/offloading/device_resident_arg_promotion_pass.h"

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sdfg/types/utils.h"

#include "sdfg/analysis/users.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/data_flow_graph.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/data_flow/memlet.h"
#include "sdfg/memory/lifetime.h"
#include "sdfg/memory/pointer.h"
#include "sdfg/structured_control_flow/block.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/targets/offloading/data_offloading_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/type.h"
#include "sdfg/visitor/immutable_structured_sdfg_visitor.h"

namespace sdfg {
namespace passes {

namespace {

/**
 * @brief Finds whether any pointer-argument access node is touched by a node
 *        other than a boundary offloading node (i.e. host-side compute).
 *
 * `visit()` returns true as soon as such a "disqualifying" use is found.
 */
class HostUseFinder : public visitor::ImmutableStructuredSDFGVisitor {
private:
    const std::unordered_set<std::string>& ptr_args_;

    static bool is_offloading(const data_flow::DataFlowNode& node) {
        return dynamic_cast<const offloading::DataOffloadingNode*>(&node) != nullptr;
    }

public:
    HostUseFinder(
        StructuredSDFG& sdfg,
        analysis::AnalysisManager& analysis_manager,
        const std::unordered_set<std::string>& ptr_args
    )
        : visitor::ImmutableStructuredSDFGVisitor(sdfg, analysis_manager), ptr_args_(ptr_args) {
    }

    bool accept(structured_control_flow::Block& node) override {
        auto& dataflow = node.dataflow();
        for (const auto* access : dataflow.data_nodes()) {
            if (ptr_args_.find(access->data()) == ptr_args_.end()) {
                continue;
            }
            // Every neighbor of a promotable argument's access node must be a
            // boundary offloading node.
            for (const auto& memlet : dataflow.out_edges(*access)) {
                if (!is_offloading(memlet.dst())) {
                    return true;
                }
            }
            for (const auto& memlet : dataflow.in_edges(*access)) {
                if (!is_offloading(memlet.src())) {
                    return true;
                }
            }
        }
        return false;
    }
};

/**
 * @brief A single boundary offloading node together with the host argument and
 *        device-buffer container it connects.
 */
struct OffloadRecord {
    structured_control_flow::Block* block;
    offloading::DataOffloadingNode* node;
    std::string host; ///< host-side container (the `_hst` endpoint), empty if none
    std::string dev; ///< device-buffer container (the `_dev` endpoint)
    const types::IType* dev_type = nullptr; ///< type of the `_dev` memlet
    bool alloc; ///< node allocates the device buffer
    bool transfer; ///< node performs an H2D/D2H copy (carries a host endpoint)
};

/**
 * @brief Collects every boundary offloading node (with its host/device
 *        endpoints) and every container that participates in a reference or
 *        dereference memlet (which would make device-buffer aliasing unsafe).
 */
class OffloadingCollector : public visitor::ImmutableStructuredSDFGVisitor {
private:
    std::vector<OffloadRecord>& records_;
    std::unordered_set<std::string>& aliased_containers_;

public:
    OffloadingCollector(
        StructuredSDFG& sdfg,
        analysis::AnalysisManager& analysis_manager,
        std::vector<OffloadRecord>& records,
        std::unordered_set<std::string>& aliased_containers
    )
        : visitor::ImmutableStructuredSDFGVisitor(sdfg, analysis_manager), records_(records),
          aliased_containers_(aliased_containers) {
    }

    bool accept(structured_control_flow::Block& node) override {
        auto& dataflow = node.dataflow();
        for (auto* libnode : dataflow.library_nodes()) {
            auto* offload = dynamic_cast<offloading::DataOffloadingNode*>(libnode);
            if (offload == nullptr) {
                continue;
            }
            OffloadRecord record;
            record.block = &node;
            record.node = offload;
            record.alloc = offload->is_alloc();
            record.transfer = offload->has_transfer();
            for (const auto& memlet : dataflow.in_edges(*offload)) {
                const auto* src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
                if (src == nullptr) {
                    continue;
                }
                if (memlet.dst_conn() == "_hst") {
                    record.host = src->data();
                } else if (memlet.dst_conn() == "_dev") {
                    record.dev = src->data();
                    record.dev_type = &memlet.base_type();
                }
            }
            for (const auto& memlet : dataflow.out_edges(*offload)) {
                const auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst());
                if (dst == nullptr) {
                    continue;
                }
                if (memlet.src_conn() == "_dev") {
                    record.dev = dst->data();
                    record.dev_type = &memlet.base_type();
                }
            }
            records_.push_back(record);
        }
        // Any container reached through a reference/dereference memlet may be an
        // alias of another buffer; eliding its staging would be unsafe.
        for (const auto& memlet : dataflow.edges()) {
            if (memlet.type() == data_flow::Reference || memlet.type() == data_flow::Dereference_Src ||
                memlet.type() == data_flow::Dereference_Dst) {
                if (const auto* src = dynamic_cast<const data_flow::AccessNode*>(&memlet.src())) {
                    aliased_containers_.insert(src->data());
                }
                if (const auto* dst = dynamic_cast<const data_flow::AccessNode*>(&memlet.dst())) {
                    aliased_containers_.insert(dst->data());
                }
            }
        }
        return false;
    }
};


/// The user Users records at @p access.
analysis::User* user_at(analysis::Users& users, const data_flow::AccessNode& access) {
    for (auto* user : users.uses(access.data())) {
        if (user->element() == &access) {
            return user;
        }
    }
    return nullptr;
}

/// The access node of @p record's device buffer.
const data_flow::AccessNode* device_access(const OffloadRecord& record) {
    auto& graph = record.block->dataflow();
    for (auto& memlet : graph.in_edges(*record.node)) {
        if (memlet.dst_conn() == "_dev") {
            return dynamic_cast<const data_flow::AccessNode*>(&memlet.src());
        }
    }
    return memory::allocated(graph, *record.node);
}

/**
 * Drops from @p eligible the buffers that aliasing to their argument would change. A staging buffer is a copy: the
 * argument sees the kernels' writes to it only at a copy out, and another copy of the argument sees none of them.
 * Aliased, the argument sees every write at once. So a written buffer stays staged unless a copy out to its argument
 * follows each write on every path, and two copies of one argument live at once stay staged if either is written.
 */
void keep_faithful(
    StructuredSDFG& sdfg,
    analysis::AnalysisManager& analysis_manager,
    const std::vector<OffloadRecord>& records,
    std::unordered_map<std::string, std::string>& eligible
) {
    auto& users = analysis_manager.get<analysis::Users>();
    struct Staging {
        std::vector<analysis::User*> writes;
        std::vector<analysis::User*> copies_out;
        const data_flow::AccessNode* allocation = nullptr;
        const data_flow::AccessNode* release = nullptr;
        bool unresolved = false;
    };
    std::unordered_map<std::string, Staging> stagings;
    for (auto& [dev, arg] : eligible) {
        auto& staging = stagings[dev];
        for (auto* use : users.uses(dev)) {
            auto* access = dynamic_cast<data_flow::AccessNode*>(use->element());
            bool offloading = false;
            if (access) {
                auto& graph = access->get_parent();
                for (auto& memlet : graph.out_edges(*access)) {
                    offloading = offloading || dynamic_cast<const offloading::DataOffloadingNode*>(&memlet.dst());
                }
                for (auto& memlet : graph.in_edges(*access)) {
                    offloading = offloading || dynamic_cast<const offloading::DataOffloadingNode*>(&memlet.src());
                }
            }
            if (offloading) {
                continue;
            }
            // A kernel's use: a write if its block writes the buffer or lets the pointer reach other names.
            auto* scope = analysis::Users::scope(use);
            auto pointer = scope ? memory::uses(sdfg, *scope, dev) : memory::PointerUse{};
            if (!access || !scope || pointer.writes || pointer.aliased()) {
                staging.writes.push_back(use);
            }
        }
    }
    for (auto& record : records) {
        auto found = stagings.find(record.dev);
        if (found == stagings.end()) {
            continue;
        }
        auto& staging = found->second;
        auto& graph = record.block->dataflow();
        if (record.node->is_d2h() && record.host == eligible.at(record.dev)) {
            auto* access = device_access(record);
            auto* user = access ? user_at(users, *access) : nullptr;
            if (user) {
                staging.copies_out.push_back(user);
            } else {
                staging.unresolved = true;
            }
        }
        if (auto* allocation = memory::allocated(graph, *record.node)) {
            staging.unresolved = staging.unresolved || staging.allocation;
            staging.allocation = allocation;
        }
        if (auto* release = memory::released(graph, *record.node)) {
            staging.unresolved = staging.unresolved || staging.release;
            staging.release = release;
        }
    }

    std::unordered_set<std::string> unfaithful;
    for (auto& [dev, staging] : stagings) {
        for (auto* write : staging.writes) {
            bool written_back = std::any_of(staging.copies_out.begin(), staging.copies_out.end(), [&](auto* copy) {
                return users.post_dominates(*copy, *write);
            });
            if (staging.unresolved || !written_back) {
                unfaithful.insert(dev);
            }
        }
    }
    // Copies of one argument live at once.
    for (auto& [first, first_arg] : eligible) {
        for (auto& [second, second_arg] : eligible) {
            if (first >= second || first_arg != second_arg) {
                continue;
            }
            auto& a = stagings.at(first);
            auto& b = stagings.at(second);
            if (a.writes.empty() && b.writes.empty()) {
                continue;
            }
            std::optional<memory::Lifetime> lifetime_a, lifetime_b;
            if (a.allocation && a.release) {
                lifetime_a = memory::lifetime(users, *a.allocation, *a.release);
            }
            if (b.allocation && b.release) {
                lifetime_b = memory::lifetime(users, *b.allocation, *b.release);
            }
            if (a.unresolved || b.unresolved || !lifetime_a || !lifetime_b ||
                memory::interferes(*lifetime_a, *lifetime_b, users)) {
                unfaithful.insert(first);
                unfaithful.insert(second);
            }
        }
    }
    for (auto& dev : unfaithful) {
        eligible.erase(dev);
    }
}
} // namespace

DeviceResidentArgPromotionPass::DeviceResidentArgPromotionPass(bool is_rocm) : is_rocm_(is_rocm) {
}

bool DeviceResidentArgPromotionPass::
    run_pass(builder::StructuredSDFGBuilder& builder, analysis::AnalysisManager& analysis_manager) {
    auto& sdfg = builder.subject();

    // Collect pointer arguments.
    std::unordered_set<std::string> ptr_args;
    for (const auto& name : sdfg.arguments()) {
        if (sdfg.kind(name) == types::TypeID::Pointer) {
            ptr_args.insert(name);
        }
    }
    if (ptr_args.empty()) {
        return false;
    }

    // Whole-program predicate: no pointer argument may be touched by host code.
    HostUseFinder finder(sdfg, analysis_manager, ptr_args);
    if (finder.visit()) {
        return false;
    }

    // Commit: promote all pointer arguments to device-resident storage.
    auto device_storage = is_rocm_ ? types::StorageType::AMD_Generic() : types::StorageType::NV_Generic();
    for (const auto& name : ptr_args) {
        builder.change_storage_type(name, device_storage);
    }

    // Elide the per-call staging (cudaMalloc + copy + cudaFree) for every
    // device-resident argument. The canonical pattern for a resident argument is
    //   arg --(alloc + H2D)--> dev_buf --kernel--> arg (+ D2H + free)
    // and, because the argument now lives on the device, the staging buffer can
    // simply alias the argument: the allocation becomes a reference assignment
    // `dev_buf = arg` (a pointer assignment) and the H2D/D2H copies and the free
    // become dead and are removed. Kernels keep referring to `dev_buf`, which now
    // points directly at the resident argument's memory.
    std::vector<OffloadRecord> records;
    std::unordered_set<std::string> aliased_containers;
    OffloadingCollector collector(sdfg, analysis_manager, records, aliased_containers);
    collector.visit();

    // Map each device buffer to the resident argument(s) that feed it via a copy.
    std::unordered_map<std::string, std::unordered_set<std::string>> dev_to_args;
    for (const auto& record : records) {
        if (record.transfer && !record.host.empty() && !record.dev.empty() && ptr_args.count(record.host) != 0) {
            dev_to_args[record.dev].insert(record.host);
        }
    }

    // A device buffer is eligible for elision only in the clean 1:1 case: it is
    // fed by exactly one resident argument, it is itself a transient (not an
    // argument), and it is not aliased through any reference/dereference memlet
    // (which could have been introduced by buffer reuse in earlier passes).
    std::unordered_map<std::string, std::string> eligible; // dev buffer -> resident arg
    for (const auto& [dev, args] : dev_to_args) {
        if (args.size() != 1) {
            continue;
        }
        if (ptr_args.count(dev) != 0) {
            continue;
        }
        if (aliased_containers.count(dev) != 0) {
            continue;
        }
        eligible.emplace(dev, *args.begin());
    }
    keep_faithful(sdfg, analysis_manager, records, eligible);

    for (const auto& record : records) {
        auto it = eligible.find(record.dev);
        if (it == eligible.end()) {
            continue;
        }
        const std::string& arg = it->second;
        auto* block = record.block;
        if (record.alloc) {
            // Replace the device-buffer allocation with a reference: dev = arg, typed after the buffer's memlet.
            auto ref_type = types::pointer_alias_base_type(*record.dev_type);
            builder.clear_code_node_legacy(*block, *record.node);
            auto& src = builder.add_access(*block, arg);
            auto& dst = builder.add_access(*block, record.dev);
            builder.add_reference_memlet(*block, src, dst, {symbolic::zero()}, *ref_type);
        } else {
            // H2D / D2H / free are all redundant once the buffer aliases the arg.
            builder.clear_code_node_legacy(*block, *record.node);
        }
    }

    return true;
}

} // namespace passes
} // namespace sdfg
