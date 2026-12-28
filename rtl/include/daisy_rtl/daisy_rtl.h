#pragma once

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
#include <cstddef>
extern "C" {
#endif

typedef enum __daisy_instrumentation_mode {
    __DAISY_MODE_TRACE = 0,
    __DAISY_MODE_AGGREGATE = 1,
} __daisy_instrumentation_mode_t;

enum __daisy_event_set {
    __DAISY_EVENT_SET_CPU = 0,
    __DAISY_EVENT_SET_CUDA = 1,
    __DAISY_EVENT_SET_NONE = 2,
};

typedef struct __daisy_metadata {
    // Source location
    const char* file_name;
    const char* function_name;
    long line_begin;
    long line_end;
    long column_begin;
    long column_end;

    // Docc metadata

    // SDFG-scope
    const char* sdfg_name;
    const char* sdfg_file;
    const char* arg_capture_path;
    const char* features_file;
    const char* opt_report_file;

    // Element-scope
    size_t element_id;
    const char* element_type;
    const char* target_type;

    // Loop Info
    int loopnest_index;
    size_t num_loops;
    size_t num_maps;
    size_t num_fors;
    size_t num_whiles;
    size_t max_depth;
    bool is_perfectly_nested;
    bool is_perfectly_parallel;
    bool is_elementwise;
    bool has_side_effects;

    // Example: sdfg_name + element_id
    const char* region_uuid;

    // Optional transfer-tuning session id (empty when the SDFG was not remote-tuned). Together with
    // element_id it identifies which recorded cutout produced this region.
    const char* transfer_tuning_session_id;

    // Optional original loop ID shared by provenance-grouped instrumentation regions; zero when absent.
    long long source_loop_id;

    // Optional JSON array containing every member loop's ID and source range; "[]" when ungrouped.
    const char* member_loops_json;

    // Optional JSON object containing arbitrary expected performance metrics; null when absent.
    const char* expected_performance_json;
    double vector_distance;
} __daisy_metadata_t;

// Registers a region and returns a region ID
size_t __daisy_instrumentation_init(__daisy_metadata_t* metadata, enum __daisy_event_set event_set);

// Finalizes a region
void __daisy_instrumentation_finalize(size_t region_id);

// Enter a region, starts measurement
void __daisy_instrumentation_enter(size_t region_id);

// Exit a region, stops measurement and saves data
void __daisy_instrumentation_exit(size_t region_id);

// Increments a counter with name statically
// The counters appear with the "static:::" prefix in the output
void __daisy_instrumentation_increment(size_t region_id, const char* name, long long value);
void __daisy_instrumentation_metric(size_t region_id, const char* name, double value);

// Read a region's running aggregate runtime stats (only populated in
// __DAISY_INSTRUMENTATION_MODE=aggregate). ``mean_us`` and ``variance_us2`` are
// in microseconds / microseconds^2. Returns false if the region has no samples
// yet. Lets an in-process harness decide when to stop dynamic sampling.
bool __daisy_instrumentation_stats(size_t region_id, double* mean_us, double* variance_us2, long long* count);

// Decide whether a region's in-place sampling loop should take another sample.
// Returns true while the running runtime confidence interval has not yet met the
// target CV (DOCC_MEASURE_CV) and the sample/wall-time caps (DOCC_MEASURE_MAX_SAMPLES,
// DOCC_MEASURE_MAX_SECONDS, min DOCC_MEASURE_MIN_SAMPLES) are not exhausted. Returns
// false when no aggregate stats exist (not aggregate mode), so the loop takes a
// single measurement. Only meaningful in __DAISY_INSTRUMENTATION_MODE=aggregate.
bool __daisy_instrumentation_should_continue(size_t region_id);

// Cold-sampling primitive: evict the working set from every cache level (streaming
// writes through a >LLC buffer) so the next sample re-incurs cold-start misses. No-op
// unless DOCC_MEASURE_COLD is set. Buffer size is DOCC_MEASURE_FLUSH_BYTES (default 128MB).
void __daisy_instrumentation_flush_caches(void);

// Aggregate running runtime stats over ALL regions (aggregate mode): per-iteration
// mean is the sum of the regions' means (mirrors the trace's summed durations),
// variance the sum of variances, count the min sample count across regions.
// Returns false if no region has samples yet. For the in-harness sampler.
bool __daisy_instrumentation_total_stats(double* mean_us, double* variance_us2, long long* count);

// Reset all regions' running aggregate stats (e.g. to drop warmup samples
// before the timed sampling loop). Leaves region registration intact.
void __daisy_instrumentation_reset_all(void);

// Globally enable/disable measurement. While disabled, __daisy_instrumentation_enter,
// __daisy_instrumentation_exit and the metric/increment calls are no-ops, so no
// runtime or counter samples are recorded. Registration and finalize are unaffected.
// The shared RTL has a single process-global instance, so this toggles measurement
// for every artifact loaded into the process at once. Enabled by default.
void __daisy_instrumentation_start(void);
void __daisy_instrumentation_stop(void);

// Query whether measurement is currently enabled (true by default).
bool __daisy_instrumentation_is_enabled(void);

// Called at end of instrumented function to do any cleanup or post processing before handles and libraries might destr
void __daisy_instrumentation_finalize_all(void);

// Write the trace file now. The trace is otherwise only written at normal process exit, so call
// this before ending a process without running destructors (e.g. _exit or os._exit in forked
// workers). Returns false if the trace file could not be written or the runtime is not ready.
bool __daisy_instrumentation_dump(void);

__daisy_instrumentation_mode_t __daisy_instrumentation_mode(void);

// Whether the runtime can measure: PAPI is loaded and initialized and all requested events
// (__DAISY_INSTRUMENTATION_EVENTS*) exist. The first call to any __daisy_instrumentation_* function
// initializes the runtime; initialization never terminates the process. Instrumented code
// (__daisy_instrumentation_init) aborts with the reason if the runtime is not ready.
bool __daisy_instrumentation_is_ready(void);

// Why the runtime is not ready, or NULL if it is ready.
const char* __daisy_instrumentation_error(void);

enum __daisy_counter_target {
    __DAISY_COUNTER_TARGET_CPU = 0,
    __DAISY_COUNTER_TARGET_CUDA = 1,
    __DAISY_COUNTER_TARGET_ROCM = 2,
};

enum __daisy_counter_status {
    __DAISY_COUNTER_AVAILABLE = 0,
    __DAISY_COUNTER_UNAVAILABLE = 1,
    // PAPI initializes the component (e.g. cuda, rocm) when its events are first used
    __DAISY_COUNTER_NOT_INITIALIZED = 2,
};

// Whether hardware counters of a target can be collected, i.e. PAPI's component for it is enabled.
// Without force_init this is cheap, but reports components PAPI initializes lazily as
// __DAISY_COUNTER_NOT_INITIALIZED. force_init initializes them now, which can take a while
// (~0.4s for cuda) and terminates the process if the GPU tooling aborts during initialization.
// If reason is not NULL, it is set to an explanation unless the counters are available.
enum __daisy_counter_status
__daisy_instrumentation_counter_status(enum __daisy_counter_target target, bool force_init, const char** reason);

typedef struct __daisy_capture __daisy_capture_t;

__daisy_capture_t* __daisy_capture_init(const char* name, const char* base_dir);

bool __daisy_capture_enter(__daisy_capture_t* context, size_t element_id);

void __daisy_capture_end(__daisy_capture_t* context);

void __daisy_capture_raw(
    __daisy_capture_t* context,
    int arg_idx,
    const void* data,
    size_t size,
    int primitive_type,
    bool after,
    size_t element_id
);

void __daisy_capture_1d(
    __daisy_capture_t* context,
    int arg_idx,
    const void* data,
    size_t size,
    int primitive_type,
    size_t num_elements,
    bool after,
    size_t element_id
);

void __daisy_capture_2d(
    __daisy_capture_t* context,
    int arg_idx,
    const void* data,
    size_t size,
    int primitive_type,
    size_t num_rows,
    size_t num_cols,
    bool after,
    size_t element_id
);

void __daisy_capture_3d(
    __daisy_capture_t* context,
    int arg_idx,
    const void* data,
    size_t size,
    int primitive_type,
    size_t num_x,
    size_t num_y,
    size_t num_z,
    bool after,
    size_t element_id
);

// Report fatal signals (segmentation faults, aborts, ...) on stderr with the native stack and, for code
// compiled with debug info, its source lines, then pass them on to the previously installed handler.
// Installed automatically when the library is loaded with DOCC_DEBUG set. Calling it again puts the handler
// back on top of handlers installed since (e.g. Python's faulthandler).
void __daisy_install_crash_handler(void);

#ifdef __cplusplus
}
#endif

#define __daisy_min(a, b) ((a) < (b) ? (a) : (b))
#define __daisy_max(a, b) ((a) > (b) ? (a) : (b))
#define __daisy_fma(a, b, c) a* b + c

// Implementation of integer functions for symbolic expressions
inline int __daisy_sym_pow(int base, int exp) {
    if (exp < 0) {
        return 0;
    }

    int result = 1;
    while (exp) {
        if (exp & 1) {
            result *= base;
        }
        exp >>= 1;
        base *= base;
    }
    return result;
}

#ifdef __DAISY_NVVM__

// type conversion
#define __daisy_d2i_hi __nvvm_d2i_hi
#define __daisy_d2i_lo __nvvm_d2i_lo
#define __daisy_lohi_i2d __nvvm_lohi_i2d

#define __daisy_d2i_rn __nvvm_d2i_rn
#define __daisy_d2i_rm __nvvm_d2i_rm
#define __daisy_d2i_rp __nvvm_d2i_rp
#define __daisy_d2i_rz __nvvm_d2i_rz

#define __daisy_i2d_rn __nvvm_i2d_rn
#define __daisy_i2d_rm __nvvm_i2d_rm
#define __daisy_i2d_rp __nvvm_i2d_rp
#define __daisy_i2d_rz __nvvm_i2d_rz

#define __daisy_d2f_rn __nvvm_d2f_rn
#define __daisy_d2f_rm __nvvm_d2f_rm
#define __daisy_d2f_rp __nvvm_d2f_rp
#define __daisy_d2f_rz __nvvm_d2f_rz

#define __daisy_d2ui_rn __nvvm_d2ui_rn
#define __daisy_d2ui_rm __nvvm_d2ui_rm
#define __daisy_d2ui_rp __nvvm_d2ui_rp
#define __daisy_d2ui_rz __nvvm_d2ui_rz

#define __daisy_ui2d_rn __nvvm_ui2d_rn
#define __daisy_ui2d_rm __nvvm_ui2d_rm
#define __daisy_ui2d_rp __nvvm_ui2d_rp
#define __daisy_ui2d_rz __nvvm_ui2d_rz

#define __daisy_d2ll_rn __nvvm_d2ll_rn
#define __daisy_d2ll_rm __nvvm_d2ll_rm
#define __daisy_d2ll_rp __nvvm_d2ll_rp
#define __daisy_d2ll_rz __nvvm_d2ll_rz

#define __daisy_ll2d_rn __nvvm_ll2d_rn
#define __daisy_ll2d_rm __nvvm_ll2d_rm
#define __daisy_ll2d_rp __nvvm_ll2d_rp
#define __daisy_ll2d_rz __nvvm_ll2d_rz

#define __daisy_d2ull_rn __nvvm_d2ull_rn
#define __daisy_d2ull_rm __nvvm_d2ull_rm
#define __daisy_d2ull_rp __nvvm_d2ull_rp
#define __daisy_d2ull_rz __nvvm_d2ull_rz

#define __daisy_ull2d_rn __nvvm_ull2d_rn
#define __daisy_ull2d_rm __nvvm_ull2d_rm
#define __daisy_ull2d_rp __nvvm_ull2d_rp
#define __daisy_ull2d_rz __nvvm_ull2d_rz

#define __daisy_f2i_rn __nvvm_f2i_rn
#define __daisy_f2i_rm __nvvm_f2i_rm
#define __daisy_f2i_rp __nvvm_f2i_rp
#define __daisy_f2i_rz __nvvm_f2i_rz

#define __daisy_i2f_rn __nvvm_i2f_rn
#define __daisy_i2f_rm __nvvm_i2f_rm
#define __daisy_i2f_rp __nvvm_i2f_rp
#define __daisy_i2f_rz __nvvm_i2f_rz

#define __daisy_f2ui_rn __nvvm_f2ui_rn
#define __daisy_f2ui_rm __nvvm_f2ui_rm
#define __daisy_f2ui_rp __nvvm_f2ui_rp
#define __daisy_f2ui_rz __nvvm_f2ui_rz

#define __daisy_ui2f_rn __nvvm_ui2f_rn
#define __daisy_ui2f_rm __nvvm_ui2f_rm
#define __daisy_ui2f_rp __nvvm_ui2f_rp
#define __daisy_ui2f_rz __nvvm_ui2f_rz

#define __daisy_f2ll_rn __nvvm_f2ll_rn
#define __daisy_f2ll_rm __nvvm_f2ll_rm
#define __daisy_f2ll_rp __nvvm_f2ll_rp
#define __daisy_f2ll_rz __nvvm_f2ll_rz

#define __daisy_ll2f_rn __nvvm_ll2f_rn
#define __daisy_ll2f_rm __nvvm_ll2f_rm
#define __daisy_ll2f_rp __nvvm_ll2f_rp
#define __daisy_ll2f_rz __nvvm_ll2f_rz

#define __daisy_f2ull_rn __nvvm_f2ull_rn
#define __daisy_f2ull_rm __nvvm_f2ull_rm
#define __daisy_f2ull_rp __nvvm_f2ull_rp
#define __daisy_f2ull_rz __nvvm_f2ull_rz

#define __daisy_ull2f_rn __nvvm_ull2f_rn
#define __daisy_ull2f_rm __nvvm_ull2f_rm
#define __daisy_ull2f_rp __nvvm_ull2f_rp
#define __daisy_ull2f_rz __nvvm_ull2f_rz

#define __daisy_f2bf16_rn __nvvm_f2bf16_rn
#define __daisy_f2bf16_rz __nvvm_f2bf16_rz

#define __daisy_f2h_rn __nvvm_f2h_rn

// saturate
#define __daisy_saturate_f __nvvm_saturate_f
#define __daisy_saturate_d __nvvm_saturate_d

// fma instructions
#define __daisy_fma_rn_f __nvvm_fma_rn_f
#define __daisy_fma_rn_d __nvvm_fma_rn_d

#define __daisy_fma_rm_f __nvvm_fma_rm_f
#define __daisy_fma_rm_d __nvvm_fma_rm_d

#define __daisy_fma_rp_f __nvvm_fma_rp_f
#define __daisy_fma_rp_d __nvvm_fma_rp_d

#define __daisy_fma_rz_f __nvvm_fma_rz_f
#define __daisy_fma_rz_d __nvvm_fma_rz_d

#define __daisy_fma_rn_ftz_f __nvvm_fma_rn_ftz_f

#define __daisy_fma_rm_ftz_f __nvvm_fma_rm_ftz_f

#define __daisy_fma_rp_ftz_f __nvvm_fma_rp_ftz_f

#define __daisy_fma_rz_ftz_f __nvvm_fma_rz_ftz_f

#endif // __DAISY_NVVM__

// ---------------------------------------------------------------------------
// Atomic reduce-combine helpers for nested GPU reductions.
//
// A parallel (e.g. CUDA-Y / HIP-Y scheduled) reduction merges each thread's
// partial result into a single accumulator slot with an atomic. For `add` on
// types with a native `atomicAdd` overload the code generator emits that
// directly; every other operator/type uses one of the compare-and-swap (CAS)
// helpers below. The names match what the reduce dispatchers emit:
//
//     __daisy_reduce_combine_<op>_<ctype-with-spaces-as-underscores>
//
// e.g. `__daisy_reduce_combine_max_float`, `__daisy_reduce_combine_add_long_long`.
//
// Defined for every device translation unit (CUDA `.cu` / HIP `.cpp`), so they
// are visible to the kernels regardless of which TU references them. They use
// `atomicCAS` plus the `__uint_as_float` / `__float_as_uint` /
// `__longlong_as_double` / `__double_as_longlong` bit-reinterpretation
// intrinsics: CUDA provides them as builtins, while HIP declares them in its
// runtime header, which may be included after this one; pull it in here so the
// helpers are self-sufficient regardless of include order.
#if defined(__CUDACC__) || defined(__HIPCC__)

#if defined(__HIPCC__)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

// Emit one CAS-loop combine function. TO_VAL reinterprets the CAS word as the
// typed value; FROM_VAL reinterprets the combined typed value back to the CAS
// word; COMBINE computes `cur OP val`.
#define __DAISY_REDUCE_COMBINE(NAME, TYPE, CASTYPE, TO_VAL, FROM_VAL, COMBINE) \
    static __device__ inline void NAME(TYPE* __daisy_addr, TYPE __daisy_val) { \
        CASTYPE* __daisy_p = reinterpret_cast<CASTYPE*>(__daisy_addr);         \
        CASTYPE __daisy_old = *__daisy_p;                                      \
        CASTYPE __daisy_assumed;                                               \
        do {                                                                   \
            __daisy_assumed = __daisy_old;                                     \
            TYPE __daisy_cur = (TO_VAL);                                       \
            TYPE __daisy_new = (COMBINE);                                      \
            __daisy_old = atomicCAS(__daisy_p, __daisy_assumed, (FROM_VAL));   \
        } while (__daisy_assumed != __daisy_old);                              \
    }

// Emit all four operators (add/mul/min/max) for a given accumulator type.
#define __DAISY_REDUCE_COMBINE_ALL(SUFFIX, TYPE, CASTYPE, TO_VAL, FROM_VAL)                                                 \
    __DAISY_REDUCE_COMBINE(__daisy_reduce_combine_add_##SUFFIX, TYPE, CASTYPE, TO_VAL, FROM_VAL, __daisy_cur + __daisy_val) \
    __DAISY_REDUCE_COMBINE(__daisy_reduce_combine_mul_##SUFFIX, TYPE, CASTYPE, TO_VAL, FROM_VAL, __daisy_cur* __daisy_val)  \
    __DAISY_REDUCE_COMBINE(                                                                                                 \
        __daisy_reduce_combine_min_##SUFFIX,                                                                                \
        TYPE,                                                                                                               \
        CASTYPE,                                                                                                            \
        TO_VAL,                                                                                                             \
        FROM_VAL,                                                                                                           \
        __daisy_cur < __daisy_val ? __daisy_cur : __daisy_val                                                               \
    )                                                                                                                       \
    __DAISY_REDUCE_COMBINE(                                                                                                 \
        __daisy_reduce_combine_max_##SUFFIX,                                                                                \
        TYPE,                                                                                                               \
        CASTYPE,                                                                                                            \
        TO_VAL,                                                                                                             \
        FROM_VAL,                                                                                                           \
        __daisy_cur > __daisy_val ? __daisy_cur : __daisy_val                                                               \
    )

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
__DAISY_REDUCE_COMBINE_ALL(
    _Float16,
    _Float16,
    unsigned short,
    __builtin_bit_cast(_Float16, __daisy_assumed),
    __builtin_bit_cast(unsigned short, __daisy_new)
)
// Helper suffix/type follow the codegen's bf16 C type: hip_bfloat16 on ROCm, nv_bfloat16 on CUDA.
#if defined(__HIPCC__)
__DAISY_REDUCE_COMBINE_ALL(
    hip_bfloat16,
    hip_bfloat16,
    unsigned short,
    __builtin_bit_cast(hip_bfloat16, __daisy_assumed),
    __builtin_bit_cast(unsigned short, __daisy_new)
)
#else
__DAISY_REDUCE_COMBINE_ALL(
    nv_bfloat16,
    nv_bfloat16,
    unsigned short,
    __builtin_bit_cast(nv_bfloat16, __daisy_assumed),
    __builtin_bit_cast(unsigned short, __daisy_new)
)
#endif
#endif
__DAISY_REDUCE_COMBINE_ALL(float, float, unsigned int, __uint_as_float(__daisy_assumed), __float_as_uint(__daisy_new))
__DAISY_REDUCE_COMBINE_ALL(
    double,
    double,
    unsigned long long,
    __longlong_as_double((long long) __daisy_assumed),
    (unsigned long long) __double_as_longlong(__daisy_new)
)
__DAISY_REDUCE_COMBINE_ALL(int, int, unsigned int, (int) __daisy_assumed, (unsigned int) __daisy_new)
__DAISY_REDUCE_COMBINE_ALL(
    unsigned_int, unsigned int, unsigned int, (unsigned int) __daisy_assumed, (unsigned int) __daisy_new
)
__DAISY_REDUCE_COMBINE_ALL(
    long_long, long long, unsigned long long, (long long) __daisy_assumed, (unsigned long long) __daisy_new
)
__DAISY_REDUCE_COMBINE_ALL(
    unsigned_long_long,
    unsigned long long,
    unsigned long long,
    (unsigned long long) __daisy_assumed,
    (unsigned long long) __daisy_new
)

#endif // defined(__CUDACC__) || defined(__HIPCC__)
