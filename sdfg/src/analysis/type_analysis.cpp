#include "sdfg/analysis/type_analysis.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include <symengine/integer.h>

#include "sdfg/data_flow/access_node.h"
#include "sdfg/data_flow/library_node.h"
#include "sdfg/exceptions.h"
#include "sdfg/structured_control_flow/control_flow_node.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/structure.h"
#include "sdfg/types/utils.h"
#include "sdfg/users/users.h"
#include "sdfg/visitor/for_each.h"

namespace sdfg {
namespace analysis {

namespace {

/// Whether a container of type @p declaration refers to memory elsewhere: a pointer, or a structure modeling one
/// (e.g. std::shared_ptr).
bool refers_to_memory(const types::IType& declaration) {
    if (declaration.type_id() == types::TypeID::Pointer) {
        return true;
    }
    auto structure = dynamic_cast<const types::Structure*>(&declaration);
    return structure != nullptr && structure->is_pointer_like();
}

/// Whether @p container of @p function refers to memory elsewhere (see refers_to_memory(const types::IType&)).
bool refers_to_memory(const Function& function, const std::string& container) {
    auto kind = function.kind(container);
    return kind == types::TypeID::Pointer ||
           (kind == types::TypeID::Structure && refers_to_memory(function.value_type(container)));
}

/// The static storage width of @p type in bits, if it has one.
std::optional<size_t> storage_bits(const types::IType& type) {
    auto size = types::get_type_size(type, false);
    if (size.is_null() || !SymEngine::is_a<SymEngine::Integer>(*size)) {
        return std::nullopt;
    }
    return 8 * static_cast<size_t>(SymEngine::rcp_static_cast<const SymEngine::Integer>(size)->as_int());
}

/// Whether @p node is a container's access node (not a constant).
bool is_container(const data_flow::DataFlowNode& node) {
    return dynamic_cast<const data_flow::AccessNode*>(&node) != nullptr &&
           dynamic_cast<const data_flow::ConstantNode*>(&node) == nullptr;
}

} // namespace

std::optional<ElementAccess> element_access(const data_flow::Memlet& memlet, const Function& function) {
    const data_flow::DataFlowNode* container_side = nullptr;
    bool write = false;
    switch (memlet.type()) {
        case data_flow::MemletType::Computational: {
            write = dynamic_cast<const data_flow::AccessNode*>(&memlet.src()) == nullptr;
            container_side = write ? &memlet.dst() : &memlet.src();
            auto& code_node = write ? memlet.src() : memlet.dst();
            if (auto library_node = dynamic_cast<const data_flow::LibraryNode*>(&code_node)) {
                if (library_node->is_type_agnostic()) {
                    return std::nullopt;
                }
            } else if (memlet.subset().empty() && memlet.base_type().type_id() == types::TypeID::Pointer) {
                // A tasklet using the pointer value, not the memory.
                return std::nullopt;
            }
            break;
        }
        case data_flow::MemletType::Dereference_Src:
        case data_flow::MemletType::Dereference_Dst: {
            // The slot side's memory holds the pointer loaded or stored.
            bool load = memlet.type() == data_flow::MemletType::Dereference_Src;
            container_side = load ? &memlet.src() : &memlet.dst();
            write = !load;
            break;
        }
        default:
            // A reference memlet only computes an address.
            return std::nullopt;
    }
    if (!is_container(*container_side)) {
        return std::nullopt;
    }
    auto& node = static_cast<const data_flow::AccessNode&>(*container_side);
    // A pointer-like structure used as a whole (not as a pointer) tells nothing about its pointee.
    if (memlet.base_type().type_id() == types::TypeID::Structure &&
        function.kind(node.data()) == types::TypeID::Structure && refers_to_memory(function, node.data())) {
        return std::nullopt;
    }

    auto& base_type = memlet.base_type();
    const types::IType* accessed = &base_type;
    if (auto pointer = dynamic_cast<const types::Pointer*>(&base_type)) {
        if (!pointer->has_pointee_type()) {
            return std::nullopt;
        }
        accessed = &pointer->pointee_type();
    }
    auto& leaf = types::peel_to_innermost_element(base_type);
    if (leaf.type_id() == types::TypeID::Scalar && leaf.primitive_type() == types::PrimitiveType::Void) {
        return std::nullopt;
    }
    return ElementAccess{&node, accessed, &leaf, write};
}

void TypeAnalysis::run(analysis::AnalysisManager& analysis_manager) {
    std::vector<std::string> containers;
    for (auto container : this->sdfg_.containers()) {
        auto& contType = sdfg_.raw_type(container);
        if (contType.type_id() == sdfg::types::TypeID::Pointer) {
            auto pointer_type = static_cast<const sdfg::types::Pointer*>(&sdfg_.raw_type(container));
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

    auto& users = analysis_manager.get<::sdfg::users::Users>();
    structured_control_flow::ControlFlowNode* node = &sdfg_.root();
    if (node_) {
        node = node_;
    }
    ::sdfg::users::UsersView users_view(users, *node);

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

    build(node_ ? *node_ : static_cast<structured_control_flow::ControlFlowNode&>(sdfg_.root()));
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
    auto& contType = sdfg_.raw_type(container);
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

size_t TypeAnalysis::new_node() {
    parent_.push_back(parent_.size());
    pointee_.push_back(std::nullopt);
    return parent_.size() - 1;
}

size_t TypeAnalysis::find(size_t node) {
    // A chain visits each node at most once; more steps mean a cycle, which unite() never creates.
    for (size_t steps = 0; parent_[node] != node; ++steps) {
        if (steps >= parent_.size()) {
            throw std::logic_error("TypeAnalysis: cycle in the alias classes");
        }
        parent_[node] = parent_[parent_[node]];
        node = parent_[node];
    }
    return node;
}

size_t TypeAnalysis::root(size_t node) const {
    return roots_.at(node);
}

size_t TypeAnalysis::pointee(size_t node) {
    auto r = find(node);
    if (!pointee_[r]) {
        auto target = new_node();
        pointee_[r] = target;
    }
    return find(*pointee_[r]);
}

void TypeAnalysis::unite(size_t a, size_t b) {
    std::vector<std::pair<size_t, size_t>> pending = {{a, b}};
    while (!pending.empty()) {
        auto [x, y] = pending.back();
        pending.pop_back();
        x = find(x);
        y = find(y);
        if (x == y) {
            continue;
        }
        parent_[y] = x;
        if (pointee_[x] && pointee_[y]) {
            pending.push_back({*pointee_[x], *pointee_[y]});
        } else if (!pointee_[x]) {
            pointee_[x] = pointee_[y];
        }
    }
}

size_t TypeAnalysis::memory_of(const std::string& container) {
    auto storage = storage_.at(container);
    if (refers_to_memory(sdfg_, container)) {
        return pointee(storage);
    }
    return storage;
}

void TypeAnalysis::build(structured_control_flow::ControlFlowNode& node) {
    for (auto& container : sdfg_.containers()) {
        storage_.insert({container, new_node()});
    }

    std::vector<std::pair<size_t, Evidence>> evidence;
    for (auto& container : sdfg_.containers()) {
        if (refers_to_memory(sdfg_, container) || sdfg_.kind(container) == types::TypeID::Function) {
            continue;
        }
        auto& declaration = sdfg_.value_type(container);
        auto& leaf = types::peel_to_innermost_element(declaration);
        evidence.push_back({storage_.at(container), {&declaration, &leaf, false, 0, nullptr}});
        declared_info_.insert({container, {TypeClass::Homogeneous, &leaf, storage_bits(leaf)}});
    }

    visitor::for_each_block(
        node,
        [&](structured_control_flow::Block& block) {
            for (auto& memlet : block.dataflow().edges()) {
                if (memlet.type() == data_flow::MemletType::Reference) {
                    // dst = &src[subset]: an address computation, no evidence.
                    if (!is_container(memlet.src())) {
                        continue;
                    }
                    auto& src = static_cast<const data_flow::AccessNode&>(memlet.src()).data();
                    auto& dst = static_cast<const data_flow::AccessNode&>(memlet.dst()).data();
                    auto target = memlet.subset().empty() ? storage_.at(src) : memory_of(src);
                    unite(pointee(storage_.at(dst)), target);
                    continue;
                }
                if (memlet.type() == data_flow::MemletType::Dereference_Src ||
                    memlet.type() == data_flow::MemletType::Dereference_Dst) {
                    // The slot side's memory holds pointers; the other side holds one of them.
                    bool load = memlet.type() == data_flow::MemletType::Dereference_Src;
                    auto& slot_side = load ? memlet.src() : memlet.dst();
                    auto& value_side = load ? memlet.dst() : memlet.src();
                    if (is_container(slot_side) && is_container(value_side)) {
                        auto& slot = static_cast<const data_flow::AccessNode&>(slot_side).data();
                        auto& value = static_cast<const data_flow::AccessNode&>(value_side).data();
                        unite(pointee(storage_.at(value)), pointee(memory_of(slot)));
                    }
                }
                if (auto access = element_access(memlet, sdfg_)) {
                    evidence.push_back(
                        {memory_of(access->container->data()),
                         {access->access, access->leaf, access->write, memlet.element_id(), &block}}
                    );
                }
            }
        },
        true
    );

    for (auto& [node, e] : evidence) {
        evidence_[find(node)].push_back(e);
    }

    roots_.resize(parent_.size());
    for (size_t node = 0; node < parent_.size(); ++node) {
        roots_[node] = find(node);
    }
}

TypeInfo TypeAnalysis::classify_class(size_t root, const structured_control_flow::ControlFlowNode* scope) const {
    std::vector<Evidence> visible;
    auto it = evidence_.find(root);
    if (it != evidence_.end()) {
        for (auto& e : it->second) {
            bool inside = scope == nullptr || e.block == nullptr;
            for (auto* n = e.block; !inside && n != nullptr; n = n->get_parent()) {
                inside = n == scope;
            }
            if (inside) {
                visible.push_back(e);
            }
        }
    }
    return classify(std::move(visible));
}

TypeInfo TypeAnalysis::classify(std::vector<Evidence> evidence) {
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

const TypeInfo& TypeAnalysis::info(
    const std::string& container, const structured_control_flow::ControlFlowNode* scope, std::optional<size_t> level
) const {
    auto storage = storage_.find(container);
    if (storage == storage_.end()) {
        throw InvalidSDFGException("TypeAnalysis: unknown container " + container);
    }
    bool is_pointer = refers_to_memory(sdfg_, container);
    size_t depth = level.value_or(is_pointer ? 1 : 0);

    auto key = std::make_tuple(scope, container, depth);
    auto cached = cache_.find(key);
    if (cached != cache_.end()) {
        return cached->second;
    }

    TypeInfo result;
    auto declared = declared_info_.find(container);
    if (depth == 0 && declared != declared_info_.end()) {
        result = declared->second;
    } else if (sdfg_.kind(container) != types::TypeID::Function) {
        std::optional<size_t> node = root(storage->second);
        for (size_t i = 0; i < depth && node; ++i) {
            node = pointee_[*node] ? std::optional<size_t>(root(*pointee_[*node])) : std::nullopt;
        }
        if (node) {
            result = classify_class(*node, scope);
            std::set<size_t> visited = {*node};
            for (auto next = pointee_[*node]; next && result.nested_resolved; next = pointee_[*next]) {
                auto next_root = root(*next);
                if (!visited.insert(next_root).second) {
                    break;
                }
                auto nested = classify_class(next_root, scope);
                result.nested_resolved = nested.cls == TypeClass::Homogeneous ||
                                         nested.cls == TypeClass::PseudoHeterogeneous;
                next = next_root;
            }
        }
    }
    if (depth == 1 && sdfg_.kind(container) == types::TypeID::Pointer) {
        result.declared_hint = sdfg_.pointee_hint(container);
    }
    return cache_.insert({key, result}).first->second;
}

const types::IType* TypeAnalysis::
    element_type(const std::string& container, const structured_control_flow::ControlFlowNode* scope) const {
    auto& container_info = info(container, scope);
    if (container_info.cls == TypeClass::Homogeneous || container_info.cls == TypeClass::PseudoHeterogeneous) {
        return container_info.canonical;
    }
    return nullptr;
}

const types::IType* TypeAnalysis::
    element_type_or_hint(const std::string& container, const structured_control_flow::ControlFlowNode* scope) const {
    if (auto hint = sdfg_.kind(container) == types::TypeID::Pointer ? sdfg_.pointee_hint(container) : nullptr) {
        return &types::peel_to_innermost_element(*hint, 0);
    }
    return element_type(container, scope);
}

const types::IType& TypeAnalysis::declaration(const std::string& container) const {
    auto entry = declarations_.find(container);
    if (entry == declarations_.end()) {
        auto restored = types::with_pointee(sdfg_.raw_type(container), sdfg_.pointee_hint(container));
        entry = declarations_.emplace(container, std::move(restored)).first;
    }
    return *entry->second;
}

symbolic::Expression TypeAnalysis::
    element_size(const std::string& container, const structured_control_flow::ControlFlowNode* scope) const {
    auto element = element_type(container, scope);
    if (element == nullptr) {
        return SymEngine::null;
    }
    return types::get_type_size(*element, true);
}

} // namespace analysis
} // namespace sdfg
