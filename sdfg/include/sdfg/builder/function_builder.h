#pragma once

#include <utility>

#include "sdfg/data_flow/tasklet.h"
#include "sdfg/function.h"
#include "sdfg/types/type.h"

namespace sdfg {
namespace builder {

class FunctionBuilder {
protected:
    virtual Function& function() const = 0;

    size_t new_element_id() const;

    size_t new_element_id_batch(size_t batch) const;

public:
    virtual ~FunctionBuilder() = default;

    /***** Section: Containers *****/

    void set_return_type(const types::IType& type) const;

    const types::IType& add_container(
        const std::string& name, const types::IType& type, bool is_argument = false, bool is_external = false
    ) const;

    const types::IType& add_external(const std::string& name, const types::IType& type, LinkageType linkage_type) const;

    void remove_container(const std::string& name) const;

    void change_type(const std::string& name, const types::IType& type) const;

    /**
     * @brief Declares @p name of @p from (with its declaration and, for externals, its linkage) in this function.
     *
     * @param from The function that declares @p name; may be this function
     * @param name The container to copy
     * @param role The role of the copy
     * @param new_name The name of the copy; @p name if empty
     * @throws InvalidSDFGException if @p name is not declared in @p from or the copy's name is taken
     */
    void copy_container(
        const Function& from, const std::string& name, ContainerRole role, const std::string& new_name = ""
    ) const;

    /// @brief Replaces the storage type of @p name's declaration by @p storage_type, keeping everything else.
    /// @throws InvalidSDFGException if @p name is not declared
    void change_storage_type(const std::string& name, const types::StorageType& storage_type) const;

    virtual void rename_container(const std::string& old_name, const std::string& new_name) const;

    types::StructureDefinition& add_structure(const std::string& name, bool is_packed) const;

    std::unique_ptr<types::Structure> create_vector_type(const types::Scalar& element_type, size_t vector_size);

    std::string find_new_name(std::string prefix = "tmp_") const;

    void set_element_counter(size_t element_counter);

    /**
     * @brief Replace symbolic expressions on the whole SDFG
     * @param old_expression Expression to replace
     * @param new_expression Replacement expression
     */
    virtual void replace_symbols(const symbolic::Expression old_expression, const symbolic::Expression new_expression);
    virtual void replace_symbols(const symbolic::ExpressionMapping& replacements);

    /** Common Dataflow Operations **/

    void update_tasklet(data_flow::Tasklet& tasklet, const data_flow::TaskletCode code);
};

} // namespace builder
} // namespace sdfg
