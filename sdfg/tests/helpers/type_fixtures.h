#pragma once

#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "sdfg/analysis/type_analysis.h"
#include "sdfg/builder/structured_sdfg_builder.h"
#include "sdfg/data_flow/library_nodes/stdlib/free.h"
#include "sdfg/data_flow/library_nodes/stdlib/malloc.h"
#include "sdfg/data_flow/library_nodes/stdlib/memset.h"
#include "sdfg/symbolic/symbolic.h"
#include "sdfg/types/pointer.h"
#include "sdfg/types/utils.h"

namespace sdfg::test {

/**
 * @brief Builds small SDFGs for type-analysis regression tests.
 *
 * Wraps a CPU StructuredSDFGBuilder. Every memlet helper appends its own block to the root sequence, so the
 * accesses of a test stay independent of each other. Memlets are shaped like the ones the LLVM frontend lifts.
 */
class TypeSdfg {
    builder::StructuredSDFGBuilder builder_;

    /// @brief Declares a fresh transient scalar holding the element that @p base_type addresses with @p subset.
    std::string element_temp(const types::IType& base_type, const data_flow::Subset& subset) {
        auto element = types::infer_type(builder_.subject(), base_type, subset);
        auto name = builder_.find_new_name("_elem");
        builder_.add_container(name, *element);
        return name;
    }

public:
    TypeSdfg() : builder_("type_sdfg", FunctionType_CPU) {
    }

    /// @brief The builder, for declarations or nodes the helpers below do not cover.
    builder::StructuredSDFGBuilder& builder() {
        return builder_;
    }

    /// @brief The SDFG under construction.
    StructuredSDFG& sdfg() {
        return builder_.subject();
    }

    /// @brief Declares an opaque pointer container @p name, as an argument if @p arg is set.
    void ptr(const std::string& name, bool arg = false) {
        builder_.add_container(name, types::Pointer(), arg);
    }

    /// @brief Reads `c[subset]` through @p base_type into a fresh scalar; returns the read memlet.
    data_flow::Memlet& read(const std::string& c, const data_flow::Subset& subset, const types::IType& base_type) {
        auto temp = element_temp(base_type, subset);
        auto& block = builder_.add_block(sdfg().root());
        auto& src = builder_.add_access(block, c);
        auto& dst = builder_.add_access(block, temp);
        auto& tasklet = builder_.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        auto& memlet = builder_.add_computational_memlet(block, src, tasklet, "_in", subset, base_type);
        builder_.add_computational_memlet(block, tasklet, "_out", dst, {}, sdfg().type(temp));
        return memlet;
    }

    /// @brief Writes a fresh scalar to `c[subset]` through @p base_type; returns the write memlet.
    data_flow::Memlet& write(const std::string& c, const data_flow::Subset& subset, const types::IType& base_type) {
        auto temp = element_temp(base_type, subset);
        auto& block = builder_.add_block(sdfg().root());
        auto& src = builder_.add_access(block, temp);
        auto& dst = builder_.add_access(block, c);
        auto& tasklet = builder_.add_tasklet(block, data_flow::TaskletCode::assign, "_out", {"_in"});
        builder_.add_computational_memlet(block, src, tasklet, "_in", {}, sdfg().type(temp));
        return builder_.add_computational_memlet(block, tasklet, "_out", dst, subset, base_type);
    }

    /// @brief Address computation `dst = &src[subset]` interpreted through @p base_type (a GEP).
    data_flow::Memlet& gep(
        const std::string& dst, const std::string& src, const data_flow::Subset& subset, const types::IType& base_type
    ) {
        auto& block = builder_.add_block(sdfg().root());
        auto& src_node = builder_.add_access(block, src);
        auto& dst_node = builder_.add_access(block, dst);
        return builder_.add_reference_memlet(block, src_node, dst_node, subset, base_type);
    }

    /**
     * @brief Pointer copy `dst = src`.
     *
     * Lifted like the LLVM frontend does (`lifting.cpp`, phi/select handling): a reference to element 0 of
     * `src` viewed as `void**`. A reference with an empty subset would instead take the address of `src` itself.
     */
    data_flow::Memlet& alias(const std::string& dst, const std::string& src) {
        types::Pointer opaque;
        return gep(dst, src, {symbolic::zero()}, types::Pointer(static_cast<const types::IType&>(opaque)));
    }

    /// @brief Pointer load `dst = *src`, where @p base_type is the pointer-to-pointer type of `src`.
    data_flow::Memlet& load_ptr(const std::string& dst, const std::string& src, const types::IType& base_type) {
        auto& block = builder_.add_block(sdfg().root());
        auto& src_node = builder_.add_access(block, src);
        auto& dst_node = builder_.add_access(block, dst);
        return builder_.add_dereference_memlet(block, src_node, dst_node, true, base_type);
    }

    /// @brief `memset(c, 0, bytes)` with an opaque pointer connector, as lifted from `llvm.memset`.
    data_flow::Memlet& memset(const std::string& c, const symbolic::Expression& bytes) {
        auto& block = builder_.add_block(sdfg().root());
        auto& node = builder_.add_library_node<stdlib::MemsetNode>(block, DebugInfo(), symbolic::zero(), bytes);
        auto& ptr = builder_.add_access(block, c);
        return builder_.add_computational_memlet(block, ptr, node, "_ptr", {}, types::Pointer());
    }

    /// @brief `c = malloc(bytes)` with an opaque pointer result, as lifted from a `malloc` call.
    data_flow::Memlet& malloc(const std::string& c, const symbolic::Expression& bytes) {
        auto& block = builder_.add_block(sdfg().root());
        auto& node = builder_.add_library_node<stdlib::MallocNode>(block, DebugInfo(), bytes);
        auto& ptr = builder_.add_access(block, c);
        return builder_.add_computational_memlet(block, node, "_ret", ptr, {}, types::Pointer());
    }

    /// @brief `free(c)` with an opaque pointer argument, as lifted from a `free` call.
    data_flow::Memlet& free(const std::string& c) {
        auto& block = builder_.add_block(sdfg().root());
        auto& node = builder_.add_library_node<stdlib::FreeNode>(block, DebugInfo());
        auto& ptr = builder_.add_access(block, c);
        return builder_.add_computational_memlet(block, ptr, node, "_ptr", {}, types::Pointer());
    }
};

/// @brief Readable name of a TypeClass for failure messages.
inline std::string to_string(analysis::TypeClass cls) {
    switch (cls) {
        case analysis::TypeClass::Homogeneous:
            return "Homogeneous";
        case analysis::TypeClass::PseudoHeterogeneous:
            return "PseudoHeterogeneous";
        case analysis::TypeClass::Heterogeneous:
            return "Heterogeneous";
        case analysis::TypeClass::Unknown:
            return "Unknown";
    }
    return "?";
}

/// @brief Readable form of an optional type for failure messages.
inline std::string to_string(const types::IType* type) {
    return type ? type->print() : std::string("nullptr");
}

/**
 * @brief Checks `TypeAnalysis::info(container)` against the expected class, canonical element (nullptr: none) and
 * element width. Prints the full TypeInfo on mismatch.
 */
inline void expect_info(
    const analysis::TypeAnalysis& type_analysis,
    const std::string& container,
    analysis::TypeClass cls,
    const types::IType* canonical,
    std::optional<size_t> bits
) {
    auto& info = type_analysis.info(container);
    bool canonical_equal = (info.canonical == nullptr || canonical == nullptr) ? info.canonical == canonical
                                                                               : *info.canonical == *canonical;
    EXPECT_TRUE(info.cls == cls && canonical_equal && info.element_bits == bits)
        << "info of '" << container << "': expected {" << to_string(cls) << ", " << to_string(canonical) << ", "
        << (bits ? std::to_string(*bits) : "nullopt") << "}, got {" << to_string(info.cls) << ", "
        << to_string(info.canonical) << ", " << (info.element_bits ? std::to_string(*info.element_bits) : "nullopt")
        << "}, hint " << to_string(info.declared_hint);
}

/**
 * @brief Checks `TypeAnalysis::get_outer_type(container)` against @p expected (nullptr: no unique type).
 *
 * Prints both types on mismatch.
 */
inline void expect_outer_type(
    const analysis::TypeAnalysis& type_analysis, const std::string& container, const types::IType* expected
) {
    auto actual = type_analysis.get_outer_type(container);
    bool equal = (actual == nullptr || expected == nullptr) ? actual == expected : *actual == *expected;
    EXPECT_TRUE(equal) << "outer type of '" << container << "': expected "
                       << (expected ? expected->print() : std::string("nullptr")) << ", got "
                       << (actual ? actual->print() : std::string("nullptr"));
}

} // namespace sdfg::test
