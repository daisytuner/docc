#pragma once

#include <concepts>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "sdfg/transformations/transformation.h"
#include "sdfg/transformations/transformation_schema.h"

namespace sdfg::transformations {

template<typename T>
concept replayable_transformation_concept = std::derived_from<T, Transformation> &&
                                            requires(
                                                builder::StructuredSDFGBuilder& builder,
                                                const nlohmann::json& desc,
                                                const T& transformation,
                                                nlohmann::json& out
                                            ) {
                                                { T::from_json(builder, desc) } -> std::same_as<T>;
                                                { transformation.to_json(out) } -> std::same_as<void>;
                                            };

class TransformationRegistry {
public:
    using Factory =
        std::function<std::unique_ptr<Transformation>(builder::StructuredSDFGBuilder&, const nlohmann::json&)>;

    void add(const std::string& name, Factory factory) {
        if (!factory || !factories_.emplace(name, std::move(factory)).second) {
            throw std::invalid_argument("Invalid or duplicate transformation registration: " + name);
        }
    }

    template<replayable_transformation_concept T>
    void add(const std::string& name) {
        add(name, [](builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) {
            return std::unique_ptr<Transformation>(new T(T::from_json(builder, desc)));
        });
    }

    bool contains(const std::string& name) const {
        return factories_.contains(name);
    }

    std::unique_ptr<Transformation> create(builder::StructuredSDFGBuilder& builder, const nlohmann::json& desc) const {
        if (!desc.contains("transformation_type") || !desc.at("transformation_type").is_string()) {
            throw InvalidTransformationDescriptionException("Missing transformation_type");
        }
        const auto name = desc.at("transformation_type").get<std::string>();
        auto it = factories_.find(name);
        if (it == factories_.end()) {
            throw InvalidTransformationDescriptionException("Unknown transformation: " + name);
        }
        auto transformation = it->second(builder, desc);
        if (!transformation) {
            throw InvalidTransformationDescriptionException("Factory returned no transformation: " + name);
        }
        return transformation;
    }

private:
    std::unordered_map<std::string, Factory> factories_;
};

inline bool verify_transformation_round_trip(
    const TransformationRegistry& registry,
    builder::StructuredSDFGBuilder& builder,
    const nlohmann::json& desc,
    std::string& error_out
) {
    auto first = registry.create(builder, desc);
    nlohmann::json canonical;
    first->to_json(canonical);
    if (!validate_transformation_schema(canonical, error_out)) {
        error_out = "to_json() produced a schema-invalid description: " + error_out;
        return false;
    }
    if (desc.at("transformation_type") != canonical.at("transformation_type")) {
        error_out = "transformation_type changed across round-trip";
        return false;
    }
    auto second = registry.create(builder, canonical);
    nlohmann::json canonical_again;
    second->to_json(canonical_again);
    if (canonical != canonical_again) {
        error_out = "from_json/to_json is not a stable round-trip: " + canonical.dump() +
                    " != " + canonical_again.dump();
        return false;
    }
    return true;
}

} // namespace sdfg::transformations
