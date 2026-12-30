#pragma once

#include <string>

#include <cstdint>
#include <string>
#include <string_view>

#include <sdfg/options.h>

/**
 * @file
 * The options of the Axelera target, all under `axelera.`. The plugin registers them (see register_plugin).
 */

namespace docc::target::axelera {

using namespace sdfg;

/// The generation of AI processors to compile for, such as "metis" (see arches); empty for DOCC_AXELERA_ARCH, else
/// Metis (see arch).
inline constexpr OptionKey<std::string> ARCH{"axelera.arch"};

/// AI cores a datapath loop is split across, in contiguous chunks: the most up to this many that split it evenly. At
/// most the AI cores of the generation; 0, the default, for all of them (see num_cores).
inline constexpr OptionKey<int64_t> NUM_CORES{"axelera.num_cores"};

/// The fewest PWORDs per core a datapath over one row splits its lanes into. The cores then synchronize, which costs
/// more than streaming 64 PWORDs per core takes on Metis: an RMS norm of 16384 floats runs 15% faster on one core.
inline constexpr OptionKey<int64_t> MIN_CORE_PWORDS{"axelera.min_core_pwords"};
inline constexpr int64_t DEFAULT_MIN_CORE_PWORDS = 128;

/// SDFG metadata naming, comma-separated, the arguments the caller keeps the same across calls, such as the weights
/// docc.axelera.prepared_weights prepares: the module declares them, and a loaded module keeps them in DDR.
inline constexpr std::string_view CONSTANT_ARGUMENTS = "axelera.constant_arguments";

/// SDFG metadata naming, comma-separated, arguments that stay on the device across calls and whose stores the host
/// never reads back, such as the Ozaki slices of a KV cache docc.axelera.prepared_state keeps there: the host uploads
/// them only when it changes them itself, so their stores need no host-passed position and return no rows.
inline constexpr std::string_view DEVICE_STATE = "axelera.device_state";

} // namespace docc::target::axelera
