#include <sdfg/transformations/replayer.h>

#include <iostream>

#include <sdfg/transformations/transformation_registry.h>

namespace sdfg {
namespace transformations {

void Replayer::replay(
    builder::StructuredSDFGBuilder& builder,
    analysis::AnalysisManager& analysis_manager,
    const nlohmann::json& transformation_data,
    bool skip_if_not_applicable,
    size_t loopnest_index
) {
    if (!transformation_data.is_array()) {
        throw std::runtime_error("Transformation data must be an array.");
    }

    for (const auto& desc : transformation_data) {
        auto transformation = registry_.create(builder, desc);
        auto transformation_name = desc.at("transformation_type").get<std::string>();
#ifndef NDEBUG
        std::string round_trip_error;
        if (!verify_transformation_round_trip(registry_, builder, desc, round_trip_error)) {
            throw transformations::InvalidTransformationDescriptionException(
                "Transformation '" + transformation_name +
                "' failed from_json/to_json verification: " + round_trip_error
            );
        }
#endif
        if (!transformation->can_be_applied(builder, analysis_manager)) {
            if (!skip_if_not_applicable) {
                throw InvalidTransformationException("Transformation " + transformation->name() + " cannot be applied.");
            }
        } else {
            transformation->apply(builder, analysis_manager);
        }

#ifndef NDEBUG
        std::cout << "Applied transformation: " << transformation_name << std::endl;
        builder.subject().validate();
#endif

        analysis_manager.invalidate_all();
    }
}


} // namespace transformations
} // namespace sdfg
