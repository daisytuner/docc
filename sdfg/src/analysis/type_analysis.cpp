#include "sdfg/analysis/type_analysis.h"

#include <algorithm>
#include <numeric>

#include <symengine/integer.h>

#include "sdfg/analysis/users.h"
#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/exceptions.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/utils.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace analysis {

namespace {

/// The static storage width of @p type in bits, if it has one.
std::optional<size_t> storage_bits(const types::IType& type) {
    auto size = types::get_type_size(type, false);
    if (size.is_null() || !SymEngine::is_a<SymEngine::Integer>(*size)) {
        return std::nullopt;
    }
    return 8 * static_cast<size_t>(SymEngine::rcp_static_cast<const SymEngine::Integer>(size)->as_int());
}

} // namespace

void TypeAnalysis::run(analysis::AnalysisManager& analysis_manager) {
    std::vector<std::string> containers;
    for (auto container : this->sdfg_.containers()) {
        auto& contType = sdfg_.type(container);
        if (contType.type_id() == sdfg::types::TypeID::Pointer) {
            auto pointer_type = static_cast<const sdfg::types::Pointer*>(&sdfg_.type(container));
            if (!pointer_type->has_pointee_type()) {
                containers.push_back(container);
            }
        } else if (contType.type_id() == sdfg::types::TypeID::Structure) { // we model std::shared_ptr as pointer-like
                                                                           // structure
            // if we find uses of it AS a pointer those can also be used
            auto struct_type = static_cast<const sdfg::types::Structure&>(contType);
            if (struct_type.is_pointer_like()) {
                containers.push_back(container);
            }
        }
    }

    auto& users = analysis_manager.get<Users>();
    structured_control_flow::ControlFlowNode* node = &sdfg_.root();
    if (node_) {
        node = node_;
    }
    UsersView users_view(users, *node);

    for (auto container : containers) {
        // iterate over writes
        for (auto user : users_view.writes(container)) {
            auto access_node = dynamic_cast<data_flow::AccessNode*>(user->element());
            if (access_node == nullptr) {
                continue;
            }

            for (auto& memlet : access_node->get_parent().in_edges(*access_node)) {
                auto base_type = &memlet.base_type();
                if (base_type->type_id() == types::TypeID::Pointer) {
                    auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                    if (!pointer_type->has_pointee_type()) {
                        continue;
                    }
                } else if (base_type->type_id() == types::TypeID::Structure) { // pointer-likes may also be used raw.
                                                                               // Cannot glean anything from those
                                                                               // accesses directly
                    continue;
                }

                if (memlet.type() == data_flow::MemletType::Dereference_Src) {
                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        base_type = &pointer_type->pointee_type();

                    } /* else if (base_type->type_id() == types::TypeID::Array) {
                        auto array_type = dynamic_cast<const types::Array*>(base_type);
                        base_type = &array_type->element_type();
                    } */

                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto inner_pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        if (!inner_pointer_type->has_pointee_type()) {
                            continue;
                        }
                    }
                }

                if (this->type_map_.find(container) == this->type_map_.end()) {
                    this->type_map_.insert({container, {base_type}});
                    continue;
                } else {
                    bool insert = true;
                    for (auto type : this->type_map_.at(container)) {
                        if (*type == *base_type) {
                            insert = false;
                            break;
                        }
                    }
                    if (insert) {
                        this->type_map_.at(container).insert(base_type);
                    }
                }
            }
        }

        // iterate over reads
        for (auto user : users_view.reads(container)) {
            // Pointers may be used in symbolic conditions
            auto access_node = dynamic_cast<data_flow::AccessNode*>(user->element());
            if (access_node == nullptr) {
                continue;
            }

            for (auto& memlet : access_node->get_parent().out_edges(*access_node)) {
                auto base_type = &memlet.base_type();
                if (base_type->type_id() == types::TypeID::Pointer) {
                    auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                    if (!pointer_type->has_pointee_type()) {
                        continue;
                    }
                } else if (base_type->type_id() == types::TypeID::Structure) { // pointer-likes may also be used raw.
                                                                               // Cannot glean anything from those
                                                                               // accesses directly
                    continue;
                }

                if (memlet.type() == data_flow::MemletType::Dereference_Dst) {
                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        base_type = &pointer_type->pointee_type();

                    } /* else if (base_type->type_id() == types::TypeID::Array) {
                        auto array_type = dynamic_cast<const types::Array*>(base_type);
                        base_type = &array_type->element_type();
                    } */

                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto inner_pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        if (!inner_pointer_type->has_pointee_type()) {
                            continue;
                        }
                    }
                }
                if (this->type_map_.find(container) == this->type_map_.end()) {
                    this->type_map_.insert({container, {base_type}});
                    continue;
                } else {
                    bool insert = true;
                    for (auto type : this->type_map_.at(container)) {
                        if (*type == *base_type) {
                            insert = false;
                            break;
                        }
                    }
                    if (insert) {
                        this->type_map_.at(container).insert(base_type);
                    }
                }
            }
        }

        // iterate over views
        for (auto user : users_view.views(container)) {
            auto access_node = dynamic_cast<data_flow::AccessNode*>(user->element());
            if (access_node == nullptr) {
                continue;
            }
            for (auto& memlet : access_node->get_parent().out_edges(*access_node)) {
                auto base_type = &memlet.base_type();
                if (base_type->type_id() == types::TypeID::Pointer) {
                    auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                    if (!pointer_type->has_pointee_type()) {
                        continue;
                    }
                } else if (base_type->type_id() == types::TypeID::Structure) { // pointer-likes may also be used raw.
                                                                               // Cannot glean anything from those
                                                                               // accesses directly
                    continue;
                }

                if (memlet.type() == data_flow::MemletType::Dereference_Dst) {
                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        base_type = &pointer_type->pointee_type();

                    } /* else if (base_type->type_id() == types::TypeID::Array) {
                        auto array_type = dynamic_cast<const types::Array*>(base_type);
                        base_type = &array_type->element_type();
                    } */

                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto inner_pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        if (!inner_pointer_type->has_pointee_type()) {
                            continue;
                        }
                    }
                }
                if (this->type_map_.find(container) == this->type_map_.end()) {
                    this->type_map_.insert({container, {base_type}});
                    continue;
                } else {
                    bool insert = true;
                    for (auto type : this->type_map_.at(container)) {
                        if (*type == *base_type) {
                            insert = false;
                            break;
                        }
                    }
                    if (insert) {
                        this->type_map_.at(container).insert(base_type);
                    }
                }
            }
        }

        // iterate over moves
        for (auto user : users_view.moves(container)) {
            auto access_node = dynamic_cast<data_flow::AccessNode*>(user->element());
            if (access_node == nullptr) {
                continue;
            }
            for (auto& memlet : access_node->get_parent().in_edges(*access_node)) {
                auto base_type = &memlet.base_type();
                if (base_type->type_id() == types::TypeID::Pointer) {
                    auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                    if (!pointer_type->has_pointee_type()) {
                        continue;
                    }
                } else if (base_type->type_id() == types::TypeID::Structure) {
                    continue;
                }

                if (memlet.type() == data_flow::MemletType::Dereference_Src) {
                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        base_type = &pointer_type->pointee_type();

                    } /* else if (base_type->type_id() == types::TypeID::Array) {
                        auto array_type = dynamic_cast<const types::Array*>(base_type);
                        base_type = &array_type->element_type();
                    } */

                    if (base_type->type_id() == types::TypeID::Pointer) {
                        auto inner_pointer_type = dynamic_cast<const types::Pointer*>(base_type);
                        if (!inner_pointer_type->has_pointee_type()) {
                            continue;
                        }
                    }
                }
                if (this->type_map_.find(container) == this->type_map_.end()) {
                    this->type_map_.insert({container, {base_type}});
                    continue;
                } else {
                    bool insert = true;
                    for (auto type : this->type_map_.at(container)) {
                        if (*type == *base_type) {
                            insert = false;
                            break;
                        }
                    }
                    if (insert) {
                        this->type_map_.at(container).insert(base_type);
                    }
                }
            }
        }
    }

    auto& scope = node_ ? *node_ : static_cast<structured_control_flow::ControlFlowNode&>(sdfg_.root());
    auto evidence = collect_evidence(scope);
    for (auto& container : sdfg_.containers()) {
        auto& declaration = sdfg_.type(container);
        TypeInfo info;
        if (auto pointer = dynamic_cast<const types::Pointer*>(&declaration)) {
            auto it = evidence.find(container);
            if (it != evidence.end()) {
                info = classify(it->second);
            }
            if (pointer->has_pointee_type()) {
                info.declared_hint = &pointer->pointee_type();
            }
        } else if (declaration.type_id() != types::TypeID::Function) {
            info.cls = TypeClass::Homogeneous;
            info.canonical = &types::peel_to_innermost_element(declaration);
            info.element_bits = storage_bits(*info.canonical);
        }
        info_.insert({container, info});
    }
}

TypeAnalysis::TypeAnalysis(StructuredSDFG& sdfg) : Analysis(sdfg), node_(nullptr) {
}

TypeAnalysis::TypeAnalysis(
    StructuredSDFG& sdfg, structured_control_flow::ControlFlowNode* node, AnalysisManager& analysis_manager
)
    : Analysis(sdfg), node_(node) {
    run(analysis_manager);
}

const sdfg::types::IType* TypeAnalysis::get_outer_type(const std::string& container) const {
    auto& contType = sdfg_.type(container);
    if (contType.type_id() == sdfg::types::TypeID::Pointer) {
        auto pointer_type = static_cast<const sdfg::types::Pointer*>(&contType);
        if (pointer_type->has_pointee_type()) {
            return pointer_type;
        }
    } else if (contType.type_id() == sdfg::types::TypeID::Structure &&
               static_cast<const types::Structure&>(contType).is_pointer_like()) {
    } else {
        return &contType;
    }

    auto it = type_map_.find(container);
    if (it != type_map_.end()) {
        if (it->second.size() == 1) {
            for (auto i : it->second) {
                return i;
            }
        }
    }
    return nullptr;
}

std::unordered_map<std::string, std::vector<TypeAnalysis::Evidence>> TypeAnalysis::
    collect_evidence(structured_control_flow::ControlFlowNode& node) const {
    std::unordered_map<std::string, std::vector<Evidence>> evidence;
    visitor::for_each_block(
        node,
        [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                const data_flow::DataFlowNode* container_side = nullptr;
                bool write = false;
                switch (memlet.type()) {
                    case data_flow::MemletType::Computational: {
                        write = dynamic_cast<const data_flow::AccessNode*>(&memlet.src()) == nullptr;
                        container_side = write ? &memlet.dst() : &memlet.src();
                        auto& code_node = write ? memlet.src() : memlet.dst();
                        if (auto library_node = dynamic_cast<const data_flow::LibraryNode*>(&code_node)) {
                            if (library_node->is_type_agnostic()) {
                                continue;
                            }
                        } else if (memlet.subset().empty() && memlet.base_type().type_id() == types::TypeID::Pointer) {
                            continue;
                        }
                        break;
                    }
                    case data_flow::MemletType::Dereference_Src:
                        container_side = &memlet.src();
                        break;
                    case data_flow::MemletType::Dereference_Dst:
                        container_side = &memlet.dst();
                        write = true;
                        break;
                    default:
                        continue;
                }
                auto access_node = dynamic_cast<const data_flow::AccessNode*>(container_side);
                if (access_node == nullptr || dynamic_cast<const data_flow::ConstantNode*>(access_node) != nullptr) {
                    continue;
                }

                auto& base_type = memlet.base_type();
                const types::IType* accessed = &base_type;
                if (auto pointer = dynamic_cast<const types::Pointer*>(&base_type)) {
                    if (!pointer->has_pointee_type()) {
                        continue;
                    }
                    accessed = &pointer->pointee_type();
                }
                auto& leaf = types::peel_to_innermost_element(base_type);
                if (leaf.type_id() == types::TypeID::Scalar && leaf.primitive_type() == types::PrimitiveType::Void) {
                    continue;
                }
                evidence[access_node->data()].push_back({accessed, &leaf, write, memlet.element_id()});
            }
        },
        true
    );
    return evidence;
}

TypeInfo TypeAnalysis::classify(std::vector<Evidence>& evidence) {
    TypeInfo info;
    if (evidence.empty()) {
        return info;
    }
    std::sort(evidence.begin(), evidence.end(), [](const Evidence& a, const Evidence& b) {
        return a.element_id < b.element_id;
    });

    auto& first = evidence.front();
    bool homogeneous = std::all_of(evidence.begin(), evidence.end(), [&](const Evidence& e) {
        return *e.leaf == *first.leaf && types::same_layout(*e.access, *first.access);
    });
    if (homogeneous) {
        info.cls = TypeClass::Homogeneous;
        info.canonical = first.leaf;
        info.element_bits = storage_bits(*first.leaf);
        return info;
    }

    bool pseudo = std::all_of(evidence.begin(), evidence.end(), [&](const Evidence& e) {
        return types::width_compatible(*e.leaf, *first.leaf);
    });
    if (!pseudo) {
        info.cls = TypeClass::Heterogeneous;
        size_t gcd = 0;
        for (auto& e : evidence) {
            auto bits = storage_bits(*e.leaf);
            if (!bits) {
                return info;
            }
            gcd = std::gcd(gcd, *bits);
        }
        info.element_bits = gcd;
        return info;
    }

    // Canonical element: the written leaf if all writes agree, else the most frequent leaf; ties go to the leaf
    // accessed first (lowest memlet element id).
    info.cls = TypeClass::PseudoHeterogeneous;
    const Evidence* first_write = nullptr;
    bool writes_agree = true;
    for (auto& e : evidence) {
        if (!e.write) {
            continue;
        }
        if (first_write == nullptr) {
            first_write = &e;
        } else if (!(*e.leaf == *first_write->leaf)) {
            writes_agree = false;
        }
    }
    if (first_write != nullptr && writes_agree) {
        info.canonical = first_write->leaf;
    } else {
        std::vector<std::pair<const types::IType*, size_t>> counts;
        for (auto& e : evidence) {
            auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& c) {
                return *c.first == *e.leaf;
            });
            if (it == counts.end()) {
                counts.push_back({e.leaf, 1});
            } else {
                it->second++;
            }
        }
        auto best = counts.begin();
        for (auto it = counts.begin(); it != counts.end(); ++it) {
            if (it->second > best->second) {
                best = it;
            }
        }
        info.canonical = best->first;
    }
    info.element_bits = storage_bits(*info.canonical);
    return info;
}

const TypeInfo& TypeAnalysis::info(const std::string& container) const {
    auto it = info_.find(container);
    if (it == info_.end()) {
        throw InvalidSDFGException("TypeAnalysis: unknown container " + container);
    }
    return it->second;
}

const types::IType* TypeAnalysis::element_type(const std::string& container) const {
    auto& container_info = info(container);
    if (container_info.cls == TypeClass::Homogeneous || container_info.cls == TypeClass::PseudoHeterogeneous) {
        return container_info.canonical;
    }
    return nullptr;
}

symbolic::Expression TypeAnalysis::element_size(const std::string& container) const {
    auto element = element_type(container);
    if (element == nullptr) {
        return SymEngine::null;
    }
    return types::get_type_size(*element, true);
}

} // namespace analysis
} // namespace sdfg
