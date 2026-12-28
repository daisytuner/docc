#pragma once

#include <cassert>
#include <fstream>
#include <functional>
#include <list>
#include <memory>
#include <nlohmann/json.hpp>
#include <ranges>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sdfg/element.h"
#include "sdfg/exceptions.h"
#include "sdfg/helpers/helpers.h"
#include "sdfg/symbolic/assumptions.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/array.h"
#include "sdfg/types/function.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/scalar.h"
#include "sdfg/types/structure.h"
#include "sdfg/types/tensor.h"
#include "sdfg/types/type.h"

using json = nlohmann::json;

namespace sdfg {

namespace builder {
class FunctionBuilder;
class SDFGBuilder;
class StructuredSDFGBuilder;
} // namespace builder

namespace serializer {
class JSONSerializer;
class CutoutSerializer;
} // namespace serializer

namespace analysis {
class TypeAnalysis;
} // namespace analysis

typedef StringEnum FunctionType;
inline FunctionType FunctionType_CPU{"CPU"};
inline FunctionType FunctionType_NV_GLOBAL{"NV_GLOBAL"};

enum LinkageType { LinkageType_External, LinkageType_Internal };

/// @brief How a container belongs to its function.
enum class ContainerRole { Transient, Argument, External };

class Function {
    friend class sdfg::builder::FunctionBuilder;
    friend class sdfg::builder::SDFGBuilder;
    friend class sdfg::builder::StructuredSDFGBuilder;
    friend class sdfg::analysis::TypeAnalysis;
    friend class sdfg::serializer::JSONSerializer;
    friend class sdfg::serializer::CutoutSerializer;

    types::Pointer opaque_pointer_;

    /**
     * @brief The declaration of @p name as stored, without restoring its pointee.
     *
     * Raw access for those that store or reproduce declarations: builders, serializers and analysis::TypeAnalysis.
     *
     * @throws InvalidSDFGException if @p name is not declared
     */
    const types::IType& raw_type(const std::string& name) const;

    /**
     * @brief The pointee stripped from @p name's declaration (see types::without_pointee), also of the pointers in an
     * array of pointers; nullptr if there is none.
     *
     * Only a hint; callers ask analysis::TypeAnalysis. types::with_pointee(raw_type(name), pointee_hint(name)) is the
     * declaration @p name was declared with.
     *
     * @throws InvalidSDFGException if @p name is not declared
     */
    const types::IType* pointee_hint(const std::string& name) const;

protected:
    /**
     * Last used element id
     */
    size_t element_counter_;

    // Name
    std::string name_;
    FunctionType type_;
    std::unique_ptr<types::IType> return_type_;

    // Data definition
    /// Declarations; pointer pointees are stripped into pointee_hints_ (see types::without_pointee).
    std::unordered_map<std::string, std::unique_ptr<types::IType>> containers_;
    /// The pointee stripped from each declaration that had one.
    std::unordered_map<std::string, std::unique_ptr<types::IType>> pointee_hints_;
    /// The object type of each external declared as a pointer to it.
    std::unordered_map<std::string, std::unique_ptr<types::IType>> external_object_types_;
    std::unordered_map<std::string, std::unique_ptr<types::StructureDefinition>> structures_;

    // External data
    std::vector<std::string> arguments_;
    std::vector<std::string> externals_;
    std::unordered_map<std::string, LinkageType> externals_linkage_types_;

    // Symbolic assumptions
    symbolic::Assumptions assumptions_;

    // Metadata
    std::unordered_map<std::string, std::string> metadata_;

    Function(const std::string& name, FunctionType type);
    Function(const std::string& name, FunctionType type, const types::IType& return_type);

public:
    Function(const Function& function) = delete;

    virtual ~Function() = default;

    // Static types for reserved symbols
    static const std::unique_ptr<types::Scalar> NVPTX_SYMBOL_TYPE;
    static const std::unique_ptr<types::Pointer> CONST_POINTER_TYPE;

    /***** Section: Definition *****/

    const std::string& name() const;

    void name(const std::string& name);

    FunctionType type() const;

    const types::IType& return_type() const;

    /**
     * The last used element ID
     */
    size_t element_counter() const;

    /**
     * Validates the function.
     *
     * @throw InvalidSDFGException if the function is invalid
     */
    virtual void validate() const;

    bool exists(const std::string& name) const;

    auto containers() const {
        return std::views::keys(this->containers_);
    };

    /// @deprecated Use kind(), storage_type(), value_type() or scalar_type(), or analysis::TypeAnalysis::declaration
    /// for a whole declaration.
    [[deprecated("use kind/storage_type/value_type/scalar_type or analysis::TypeAnalysis::declaration")]]
    const types::IType& type(const std::string& name) const;

    /// @brief The kind of @p name's declaration (scalar, pointer, array, structure, function, ...).
    /// @throws InvalidSDFGException if @p name is not declared
    types::TypeID kind(const std::string& name) const;

    /// @brief The storage type of @p name's declaration: where it lives and how it is managed.
    /// @throws InvalidSDFGException if @p name is not declared
    types::StorageType storage_type(const std::string& name) const;

    /**
     * @brief The value @p name holds: the declaration of a value container (scalar, array, structure, ...).
     *
     * A pointer container holds an address, not a value; what it points to is described by the memlets that access
     * it.
     *
     * @throws InvalidSDFGException if @p name is not declared or is a pointer
     */
    const types::IType& value_type(const std::string& name) const;

    /// @brief The scalar declaration of @p name (e.g. a symbol).
    /// @throws InvalidSDFGException if @p name is not declared or is not a scalar
    const types::Scalar& scalar_type(const std::string& name) const;

    /**
     * @brief The object the external @p name links to: its function signature, or the type of the global variable
     * its pointer declaration points to.
     *
     * @throws InvalidSDFGException if @p name is not an external with a known object type
     */
    const types::IType& external_object_type(const std::string& name) const;


    auto structures() const {
        return std::views::keys(this->structures_);
    };

    const types::StructureDefinition& structure(const std::string& name) const;

    const std::vector<std::string>& arguments() const;

    const std::vector<std::string>& externals() const;

    bool is_argument(const std::string& name) const;

    bool is_external(const std::string& name) const;

    bool is_transient(const std::string& name) const;

    LinkageType linkage_type(const std::string& name) const;

    symbolic::SymbolSet parameters() const;

    bool has_assumption(const symbolic::Symbol symbol) const;

    const symbolic::Assumption& assumption(const symbolic::Symbol symbol) const;

    symbolic::Assumption& assumption(const symbolic::Symbol symbol);

    const symbolic::Assumptions& assumptions() const;

    void add_metadata(const std::string& key, const std::string& value);

    void remove_metadata(const std::string& key);

    const std::string& metadata(const std::string& key) const;
    const std::string* metadata_if_exists(const std::string& key) const;

    const std::unordered_map<std::string, std::string>& metadata() const;
};
} // namespace sdfg
