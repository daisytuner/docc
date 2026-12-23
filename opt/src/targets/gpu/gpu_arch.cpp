#include "sdfg/targets/gpu/gpu_arch.h"

#include <mutex>
#include <unordered_map>
#include <vector>

#include "sdfg/structured_control_flow/structured_loop.h"

namespace sdfg::gpu {

std::ostream& operator<<(std::ostream& os, const MmaBlockSize& block_size) {
    os << block_size.m << "x" << block_size.n << "x" << block_size.k;
    return os;
}

std::string MmaBlockSize::toStr() const {
    std::stringstream ss;
    ss << "MmaBlock(" << *this << ")";
    return ss.str();
}

int GpuMmaSupport::get_integer_block_count(const symbolic::Expression& size, uint16_t block_size) {
    auto blocks = symbolic::simplify(SymEngine::div(size, symbolic::integer(block_size)));
    if (SymEngine::is_a<SymEngine::Integer>(*blocks)) {
        auto i = SymEngine::rcp_static_cast<const SymEngine::Integer>(blocks);
        if (i->as_int() > 0) {
            return static_cast<int>(i->as_int());
        }
    }
    return 0;
}

int GpuMmaSupport::get_ceil_block_count(const symbolic::Expression& size, uint16_t block_size) {
    auto s = symbolic::simplify(size);
    if (block_size > 0 && SymEngine::is_a<SymEngine::Integer>(*s)) {
        auto v = SymEngine::rcp_static_cast<const SymEngine::Integer>(s)->as_int();
        if (v > 0) {
            return static_cast<int>((v + block_size - 1) / block_size);
        }
    }
    return 0;
}

namespace {

struct ArchProvider {
    GpuArch::FromScheduleFn from_schedule;
    GpuArch::ParseNameFn parse_name;
};

std::mutex& arch_providers_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<std::string, ArchProvider>& arch_providers() {
    static std::unordered_map<std::string, ArchProvider> providers;
    return providers;
}

} // namespace

void GpuArch::register_provider(const std::string& schedule_value, FromScheduleFn from_schedule, ParseNameFn parse_name) {
    std::lock_guard<std::mutex> lock(arch_providers_mutex());
    arch_providers()[schedule_value] = ArchProvider{std::move(from_schedule), std::move(parse_name)};
}

const GpuArch* GpuArch::get_from_schedule_type(const structured_control_flow::ScheduleType& schedule) {
    FromScheduleFn fn;
    {
        std::lock_guard<std::mutex> lock(arch_providers_mutex());
        auto& providers = arch_providers();
        if (auto it = providers.find(schedule.value()); it != providers.end()) {
            fn = it->second.from_schedule;
        }
    }
    return fn ? fn(schedule) : nullptr;
}

const GpuArch* GpuArch::parse_from_name(const std::string& raw_name) {
    std::vector<ParseNameFn> parsers;
    {
        std::lock_guard<std::mutex> lock(arch_providers_mutex());
        const auto& providers = arch_providers();
        parsers.reserve(providers.size());
        for (const auto& [_, provider] : providers) {
            if (provider.parse_name) {
                parsers.push_back(provider.parse_name);
            }
        }
    }
    for (const auto& parse : parsers) {
        if (auto* arch = parse(raw_name)) {
            return arch;
        }
    }
    return nullptr;
}

namespace util {

/// Runs a command and captures its standard output. Returns std::nullopt if the
/// command could not be launched.
std::optional<std::string> run_and_capture(const std::string& command) {
    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(command.c_str(), "r"), &pclose);
    if (!pipe) {
        return std::nullopt;
    }

    std::string output;
    std::array<char, 256> buffer{};
    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe.get()) != nullptr) {
        output += buffer.data();
    }
    return output;
}

/// Trims surrounding whitespace from a string.
std::string trim(const std::string& raw) {
    const auto begin = raw.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const auto end = raw.find_last_not_of(" \t\r\n");
    return raw.substr(begin, end - begin + 1);
}

} // namespace util

} // namespace sdfg::gpu
