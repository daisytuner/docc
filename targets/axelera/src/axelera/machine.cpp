#include "docc/target/axelera/machine.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

#include "docc/target/axelera/options.h"
#include "processor_models_json.h"

namespace docc::target::axelera {

using namespace sdfg;

namespace {

/// The docc target the processor models are declared for.
constexpr const char* TARGET = "axelera";

/// The processor of a processor-model file, which declares it for the axelera target.
MachineModel parse_processor_model(const char* json_text) {
    auto model = MachineModel::from_json(json_text);
    if (model.target != TARGET) {
        throw std::runtime_error("An Axelera processor model declares a processor for the axelera target");
    }
    return model;
}

/// The processor model of each generation, by its name.
const std::map<std::string, MachineModel>& processor_models() {
    static const std::map<std::string, MachineModel> models = [] {
        std::map<std::string, MachineModel> parsed;
        for (auto& [name, json] : PROCESSOR_MODEL_JSONS) {
            parsed.emplace(std::string(name), parse_processor_model(json));
        }
        return parsed;
    }();
    return models;
}

std::string lower(std::string_view text) {
    std::string result(text);
    std::ranges::transform(result, result.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return result;
}

} // namespace

const MachineModel& Arch::processor() const {
    auto& models = processor_models();
    auto found = models.find(name_);
    if (found == models.end()) {
        throw std::runtime_error("There is no Axelera processor model of " + name_);
    }
    auto& model = found->second;
    if (!model.scratchpad("l1") || !model.scratchpad("l2") || !model.concurrency_tier("device")) {
        throw std::runtime_error("The Axelera processor model of " + name_ + " needs an l1, an l2 and cores");
    }
    // The AxScript code generator emits vectors of PWORD_LANES lanes.
    if (model.simd_lanes() != PWORD_LANES) {
        throw std::runtime_error("The SIMD width of the Axelera processor model of " + name_ + " is not a PWORD");
    }
    return model;
}

int64_t Arch::cores() const {
    return static_cast<int64_t>(processor().width("device"));
}

MachineModel Arch::processor(int64_t cores) const {
    auto model = processor();
    for (auto& level : model.concurrency) {
        if (level.name != "device") {
            continue;
        }
        if (cores < 1 || cores > static_cast<int64_t>(level.width)) {
            throw std::invalid_argument(
                "Axelera " + name_ + ": " + std::to_string(cores) + " AI cores, of " + std::to_string(level.width)
            );
        }
        level.width = static_cast<size_t>(cores);
    }
    return model;
}

int64_t Arch::dma_chunk_bytes() const {
    return static_cast<int64_t>(processor().scratchpad("l1")->transfer_overhead_bytes);
}

int64_t Arch::l1_bytes() const {
    return static_cast<int64_t>(processor().scratchpad("l1")->size_bytes);
}

int64_t Arch::l2_bytes() const {
    return static_cast<int64_t>(processor().scratchpad("l2")->size_bytes);
}

int64_t Arch::imc_bytes() const {
    return static_cast<int64_t>(processor().scratchpad("imc")->size_bytes);
}

int64_t Arch::imc_blocks() const {
    return imc_bytes() / static_cast<int64_t>(PWORD_LANES * PWORD_LANES);
}

int64_t Arch::max_mvm_reduction() const {
    return imc_bytes() / static_cast<int64_t>(PWORD_LANES);
}

int64_t Arch::staging_budget() const {
    return l1_bytes() / STAGING_SHARE;
}

int64_t Arch::transpose_budget() const {
    return l1_bytes() / 4;
}

const Arch& metis() {
    // alto still calls Metis by its code name.
    static const Arch arch("metis", "omega", false);
    return arch;
}

const std::vector<const Arch*>& arches() {
    static const std::vector<const Arch*> all{&metis()};
    return all;
}

const Arch* parse_arch(std::string_view name) {
    auto key = lower(name);
    if (key.starts_with("axelera:")) {
        key = key.substr(8);
    }
    for (auto* arch : arches()) {
        if (arch->name() == key) {
            return arch;
        }
    }
    return nullptr;
}

const Arch& arch(const sdfg::Options& options) {
    auto named = options.get(ARCH, std::string());
    std::string source = "the option " + std::string(ARCH.key);
    if (named.empty()) {
        if (const char* env = std::getenv("DOCC_AXELERA_ARCH")) {
            named = env;
            source = "DOCC_AXELERA_ARCH";
        }
    }
    if (named.empty()) {
        return metis();
    }
    auto* found = parse_arch(named);
    if (!found) {
        std::string known;
        for (auto* generation : arches()) {
            known += (known.empty() ? "" : ", ") + generation->name();
        }
        throw std::invalid_argument("Unknown Axelera architecture in " + source + ": " + named + " (" + known + ")");
    }
    return *found;
}

int64_t num_cores(const sdfg::Options& options) {
    auto cores = options.get(NUM_CORES, int64_t{0});
    auto& target = arch(options);
    // 0, the default, takes all AI cores of the generation.
    if (cores == 0) {
        return target.cores();
    }
    if (cores < 0 || cores > target.cores()) {
        throw std::invalid_argument(
            "Axelera " + target.name() + " has " + std::to_string(target.cores()) + " AI cores, not " +
            std::to_string(cores) + " (" + std::string(NUM_CORES.key) + ")"
        );
    }
    return cores;
}

} // namespace docc::target::axelera
