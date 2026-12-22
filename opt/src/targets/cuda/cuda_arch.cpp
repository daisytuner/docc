#include "sdfg/targets/cuda/cuda_arch.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "sdfg/targets/cuda/cuda.h"
#include "sdfg/targets/gpu/gpu_arch.h"

namespace sdfg::cuda {

using namespace sdfg::gpu;

namespace {

/// Parses a compute capability string like "8.6" into the integer form clang
/// uses (86). "12.0" becomes 120. Returns std::nullopt on malformed input.
static std::optional<uint32_t> cuda_parse_compute_cap(const std::string& raw) {
    const std::string trimmed = gpu::util::trim(raw);
    if (trimmed.empty()) {
        return std::nullopt;
    }

    const auto dot = trimmed.find('.');
    if (dot == std::string::npos) {
        return std::nullopt;
    }

    const std::string major_str = trimmed.substr(0, dot);
    const std::string minor_str = trimmed.substr(dot + 1);
    if (major_str.empty() || minor_str.empty()) {
        return std::nullopt;
    }

    try {
        const int major = std::stoi(major_str);
        const int minor = std::stoi(minor_str);
        // clang convention: major * 10 + minor (e.g. 8.6 -> 86, 12.0 -> 120).
        return static_cast<uint32_t>(major * 10 + minor);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::vector<CudaComputeCapability> query_cuda_compute_capabilities_impl() {
    const auto output =
        gpu::util::run_and_capture("nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null");
    if (!output) {
        return {};
    }

    // Collect the distinct device names per compute capability. std::map keeps
    // the capabilities ordered so we can emit them descending below.
    std::map<uint32_t, std::vector<std::string>> caps;
    std::istringstream lines(*output);
    std::string line;
    while (std::getline(lines, line)) {
        if (gpu::util::trim(line).empty()) {
            continue;
        }
        // Output line format is "<name>, <compute_cap>"; the compute cap is the
        // last comma-separated field, the name is everything before it.
        const auto comma = line.find_last_of(',');
        if (comma == std::string::npos) {
            continue;
        }
        const std::string name = gpu::util::trim(line.substr(0, comma));
        const auto cap = cuda_parse_compute_cap(line.substr(comma + 1));
        if (!cap) {
            continue;
        }

        auto& names = caps[*cap];
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(name);
        }
    }

    // Emit highest to lowest compute capability.
    std::vector<CudaComputeCapability> result;
    result.reserve(caps.size());
    for (auto it = caps.rbegin(); it != caps.rend(); ++it) {
        result.push_back({.compute_cap = it->first, .device_names = std::move(it->second)});
    }
    return result;
}

} // namespace

std::vector<CudaComputeCapability> query_cuda_compute_capabilities() {
    // Cache the parsed result so `nvidia-smi` is spawned at most once per process.
    static const std::vector<CudaComputeCapability> cached = query_cuda_compute_capabilities_impl();
    return cached;
}

bool CudaMmaSupport::supported_types(types::PrimitiveType input_type, types::PrimitiveType output_type) const {
    if (input_type == types::PrimitiveType::Half) {
        // we can down-convert the result below the precision that will be used for accumulation
        return this->base_support && types::is_floating_point(output_type) && types::bit_width(output_type) <= 32;
    } else if (input_type == types::PrimitiveType::BFloat) { // TF32 would go here
        // we can down-convert the result below the precision that will be used for accumulation
        return this->tf32_support && types::is_floating_point(output_type) && types::bit_width(output_type) <= 32;
    } else if (input_type == types::PrimitiveType::Double) {
        // we can down-convert the result below the precision that will be used for accumulation
        return this->fp64_support && types::is_floating_point(output_type);
    } else {
        return false;
    }
}

types::PrimitiveType CudaMmaSupport::get_accumulator_type(
    types::PrimitiveType input_type, types::PrimitiveType output_type, types::PrimitiveType desired_acc_type
) const {
    if (types::is_floating_point(input_type) && types::bit_width(input_type) <= 32) {
        return types::PrimitiveType::Float;
    } else if (input_type == types::PrimitiveType::Double) {
        return types::PrimitiveType::Double;
    } else if (types::is_integer(input_type)) {
        return types::PrimitiveType::Int32;
    } else {
        throw std::runtime_error("Unsupported MMA input type: " + std::string(types::primitive_type_to_string(input_type)));
    }
}

data_flow::ImplementationType CudaMmaSupport::get_mma_impl_type(const GpuMmaTiling& tiling) const {
    return {"CUDA_MMA"};
}

bool CudaMmaSupport::is_valid_block_size(
    const MmaBlockSize& block_size, types::PrimitiveType input_type, types::PrimitiveType acc_type
) const {
    return block_size.m == 16 && block_size.n == 16 && block_size.k == 16;
}

std::optional<GpuMmaTiling> CudaMmaSupport::get_mma_tiling(
    const symbolic::MultiExpression& res_shape,
    types::PrimitiveType input_type,
    types::PrimitiveType acc_type,
    const MmaBlockSize* block_size_hint,
    const BlockCounts* wave_tile_hint
) const {
    GpuMmaTiling tiling;
    tiling.threads_per_mma_wavefront = THREADS_PER_WAVEFRONT;
    tiling.acc_type = acc_type;
    tiling.wave_tiling = {.blocks_m = 1, .blocks_n = 1};

    if (block_size_hint && is_valid_block_size(*block_size_hint, input_type, acc_type)) {
        tiling.mma_block_size = *block_size_hint;
    } else {
        tiling.mma_block_size = DEFAULT_BLOCK_SIZE;
    }

    auto mma_blocks_m = get_integer_block_count(res_shape.at(0), tiling.mma_block_size.m);
    auto mma_blocks_n = get_integer_block_count(res_shape.at(1), tiling.mma_block_size.n);
    auto mma_blocks_k = get_integer_block_count(res_shape.at(2), tiling.mma_block_size.k);

    if (!mma_blocks_m || !mma_blocks_n || !mma_blocks_k) {
        return std::nullopt;
    }
    if (mma_blocks_m * mma_blocks_n <= 32) {
        tiling.macro_tiling = {.blocks_m = mma_blocks_m, .blocks_n = mma_blocks_n};
        // TODO: update to include wave_tiling per heuristic.
        // tiling.wave_tile_blocks_m = mma_blocks_m / 2;
        // tiling.wave_tile_blocks_n = mma_blocks_n / 2;
        // tiling.macro_blocks_m = 2;
        // tiling.macro_blocks_n = 2;
    } else {
        return std::nullopt;
    }

    if (wave_tile_hint) {
        if (GpuMmaTiling::wave_tile_divides(*wave_tile_hint, tiling.macro_tiling)) {
            int waves = (tiling.macro_tiling.blocks_m / wave_tile_hint->blocks_m) *
                        (tiling.macro_tiling.blocks_n / wave_tile_hint->blocks_n);
            if (waves * tiling.threads_per_mma_wavefront <= 1024) {
                tiling.wave_tiling = *wave_tile_hint;
            } else {
                DEBUG_PRINTLN(
                    "Wave tiling hint could not be applied because it would exceed the maximum number of threads per "
                    "block (1024)."
                );
                return std::nullopt;
            }
        } else {
            DEBUG_PRINTLN("Wave tiling hint could not be applied as it does not divide the macro tiles.");
            return std::nullopt;
        }
    }

    return tiling;
}

void CudaMmaSupport::set_mma_fragment_storage_type(
    types::StorageType& storage_type, const GpuMmaTiling& tiling, MmaFragmentType type, MmaFragmentLayout layout
) const {
    storage_type.value(MMA_STORAGE_TYPE);
    auto& size = tiling.mma_block_size;
    storage_type.args(
        {symbolic::integer(size.m),
         symbolic::integer(size.n),
         symbolic::integer(size.k),
         symbolic::integer(static_cast<int>(type)),
         symbolic::integer(static_cast<int>(layout))}
    );
}

std::vector<MmaBlockSize> CudaMmaSupport::
    get_supported_block_sizes(types::PrimitiveType input_type, types::PrimitiveType acc_type) const {
    return {DEFAULT_BLOCK_SIZE};
}

void CudaMmaSupport::emit_block_frag_type(
    std::ostream& os,
    codegen::LanguageExtension& lang_ext,
    const types::StorageType& storage_type,
    types::PrimitiveType element_type
) const {
    MmaBlockSize size{
        get_storage_type_arg_as_int(storage_type, 0),
        get_storage_type_arg_as_int(storage_type, 1),
        get_storage_type_arg_as_int(storage_type, 2)
    };
    auto type = static_cast<MmaFragmentType>(get_storage_type_arg_as_int(storage_type, 3));
    auto layout = static_cast<MmaFragmentLayout>(get_storage_type_arg_as_int(storage_type, 4));
    auto val = storage_type.value();
    emit_block_frag_type(os, lang_ext, type, size, layout, element_type, std::nullopt);
}

void CudaMmaSupport::emit_block_frag_type(
    std::ostream& os,
    codegen::LanguageExtension& lang_ext,
    MmaFragmentType type,
    const MmaBlockSize& dims,
    MmaFragmentLayout layout,
    types::PrimitiveType scalar_type,
    std::optional<std::pair<int, int>> coop_dims
) {
    os << "nvcuda::wmma::fragment<";
    switch (type) {
        case MmaFragmentType::A:
            os << "nvcuda::wmma::matrix_a, ";
            break;
        case MmaFragmentType::B:
            os << "nvcuda::wmma::matrix_b, ";
            break;
        case MmaFragmentType::C:
            os << "nvcuda::wmma::accumulator, ";
            break;
        default:
            throw std::invalid_argument("invalid fragment type");
    }
    os << dims.m << ", ";
    os << dims.n << ", ";
    os << dims.k << ", ";
    switch (scalar_type) {
        case types::PrimitiveType::BFloat:
        case types::PrimitiveType::Half:
        case types::PrimitiveType::Float:
        case types::PrimitiveType::Double:
            os << lang_ext.primitive_type(scalar_type);
            break;
        default:
            throw std::invalid_argument(
                "invalid scalar type: " + std::string(types::primitive_type_to_string(scalar_type)) +
                " on mma fragment declaration"
            );
    }

    if (layout == MmaFragmentLayout::MMA_LAYOUT_COL_MAJOR) {
        os << ", nvcuda::wmma::col_major";
    } else if (layout == MmaFragmentLayout::MMA_LAYOUT_ROW_MAJOR) {
        os << ", nvcuda::wmma::row_major";
    }

    if (coop_dims) {
        os << ", nvcuda::wmma::fragment_scheduler::coop_row_major_2d<" << coop_dims->first << ", " << coop_dims->second
           << ">";
    }
    os << ">";
}

bool CudaMmaSupport::is_mma_type(const types::StorageType& storage) {
    return storage.value() == MMA_STORAGE_TYPE;
}

const CudaArch* cuda_arch_from_schedule_type(const structured_control_flow::ScheduleType& schedule) {
    auto it = schedule.properties().find(GpuArch::ARCH_PROPERTY);
    if (it != schedule.properties().end()) {
        return cuda_arch_parse(it->second);
    } else if (auto from_env = cuda_arch_from_env()) {
        return from_env;
    } else {
        return cuda_arch_from_available_hardware();
    }
}

std::string CudaArch::unique_id() const {
    return "Cuda:sm_" + std::to_string(sm_version_);
}

std::string CudaArch::name() const {
    return "sm_" + std::to_string(sm_version_);
}

structured_control_flow::ScheduleType CudaArch::create_schedule_type() const {
    structured_control_flow::ScheduleType
        sched(sdfg::cuda::ScheduleType_CUDA_Offload::value(), structured_control_flow::ScheduleTypeCategory::Offloader);
    sched.set_property("ARCH", unique_id());
    return sched;
}

const CudaArch* cuda_arch_from_env() {
    const char* env = std::getenv("DOCC_CUDA_ARCH");
    if (env && !std::string(env).empty()) {
        auto* arch = cuda_arch_parse(env);
        if (!arch) {
            throw std::runtime_error(std::string("Unknown CUDA architecture in DOCC_CUDA_ARCH: ") + env);
        }
        return arch;
    } else {
        return nullptr;
    }
}

const CudaArch* cuda_arch_from_available_hardware() {
    auto options = query_cuda_compute_capabilities();
    if (!options.empty()) {
        return cuda_arch_parse("sm_" + std::to_string(options.front().compute_cap));
    } else {
        return nullptr;
    }
}

const CudaArch* cuda_arch_parse(const std::string& raw_name) {
    // Strip an optional case-insensitive "cuda:" prefix before matching.
    std::string name = raw_name;
    if (name.size() >= 5) {
        std::string prefix = name.substr(0, 5);
        std::transform(prefix.begin(), prefix.end(), prefix.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (prefix == "cuda:") {
            name = name.substr(5);
        }
    }

    if (name == "sm_120") {
        return &CUDA_ARCH_SM120;
    } else if (name == "sm_110") {
        return &CUDA_ARCH_SM110;
    } else if (name == "sm_107") {
        return &CUDA_ARCH_SM107;
    } else if (name == "sm_103") {
        return &CUDA_ARCH_SM103;
    } else if (name == "sm_90") {
        return &CUDA_ARCH_SM90;
    } else if (name == "sm_89") {
        return &CUDA_ARCH_SM89;
    } else if (name == "sm_87") {
        return &CUDA_ARCH_SM87;
    } else if (name == "sm_86") {
        return &CUDA_ARCH_SM86;
    } else if (name == "sm_80") {
        return &CUDA_ARCH_SM80;
    } else if (name == "sm_75") {
        return &CUDA_ARCH_SM75;
    } else if (name == "sm_70") {
        return &CUDA_ARCH_SM70;
    } else {
        return nullptr;
    }
}

CudaArch CUDA_ARCH_SM70{70, false, false, false};
CudaArch CUDA_ARCH_SM75{75, true, false, false};
CudaArch CUDA_ARCH_SM80{80, true, true, true};
CudaArch CUDA_ARCH_SM86{86, true, true, false};
CudaArch CUDA_ARCH_SM87{87, true, true, false};
CudaArch CUDA_ARCH_SM89{89, true, true, false};
CudaArch CUDA_ARCH_SM90{90, true, true, true};
CudaArch CUDA_ARCH_SM100{100, true, true, true};
CudaArch CUDA_ARCH_SM103{103, true, true, false};
CudaArch CUDA_ARCH_SM107{107, true, true, true};
CudaArch CUDA_ARCH_SM110{111, true, true, false};
CudaArch CUDA_ARCH_SM120{120, true, false, false};

} // namespace sdfg::gpu::cuda
