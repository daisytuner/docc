import ctypes
import faulthandler
import importlib.util
import json
import os
import re
import warnings
from typing import TYPE_CHECKING, Any, Optional, cast
from docc.sdfg import Scalar, Array, Pointer, Structure, PrimitiveType
from docc.compiler.artifacts import is_python_module, load_artifact

import numpy as np
import ml_dtypes

if TYPE_CHECKING:
    from docc.compiler.docc_program import DoccOptions


class DoccPerformanceWarning(UserWarning):
    """Warning emitted when a slower-than-necessary execution path is taken."""


def warn_device_residency_failed(backend):
    """Emit a one-time warning that device-residency promotion did not apply.

    Args:
        backend: The GPU backend name (e.g. "cuda", "rocm") for context.
    """
    warnings.warn(
        f"Device residency could not be enabled for this function on backend {backend}. "
        f"The function is only partially offloaded; function arguments stay in host memory before "
        f"and after execution.",
        DoccPerformanceWarning,
        stacklevel=3,
    )


def warn_host_to_device_copies(backend):
    """Emit a one-time performance warning about unnecessary host-to-device copies.

    Args:
        backend: The GPU backend name (e.g. "cuda", "rocm") for context.
    """
    warnings.warn(
        f"Device residency is enabled for this function on backend {backend}. "
        f"Function arguments are passed from host memory slowing down execution. "
        f"Provide device-resident arrays to avoid unnecessary copies and improve performance.",
        DoccPerformanceWarning,
        stacklevel=3,
    )


# Backends that live in device (GPU) memory and their matching cupy build.

# Cached (module, is_hip) once cupy has been imported and validated.
_cupy_module: tuple[Any, bool] | None = None


def import_cupy_for_target(target):
    """Import cupy and verify its build matches the SDFG ``target``.

    A single cupy installation is built for exactly one platform: either CUDA
    (``cupy-cuda*``) or ROCm/HIP (``cupy-rocm*``). ``cupy.cuda.runtime.is_hip``
    reports which one. This raises when the installed cupy build does not match
    the backend the SDFG was compiled for, so a cuda artifact is never fed
    ROCm device pointers (or vice versa).

    Args:
        target: The SDFG compilation target ("cuda" or "rocm").

    Returns:
        The imported cupy module.

    Raises:
        RuntimeError: If cupy is missing or its build does not match ``target``.
    """
    global _cupy_module
    if _cupy_module is not None:
        cupy, is_hip = _cupy_module
    else:
        try:
            import cupy
        except ImportError as exc:
            raise RuntimeError(
                f"Device-resident execution for target '{target}' requires cupy, "
                f"but it could not be imported: {exc}"
            ) from exc
        is_hip = bool(getattr(cupy.cuda.runtime, "is_hip", False))
        _cupy_module = (cupy, is_hip)

    if target in "rocm" and not is_hip:
        raise RuntimeError(
            f"SDFG target is '{target}' (ROCm/HIP) but the installed cupy is a "
            f"CUDA build. Install the ROCm cupy build (e.g. cupy-rocm-*) to run "
            f"device-resident ROCm artifacts."
        )
    if target in "cuda" and is_hip:
        raise RuntimeError(
            f"SDFG target is '{target}' (CUDA) but the installed cupy is a "
            f"ROCm/HIP build. Install the CUDA cupy build (e.g. cupy-cuda*) to "
            f"run device-resident CUDA artifacts."
        )
    return cupy


def idiv(a, b):
    """Integer division truncating toward zero, matching the C `/` emitted for `idiv`."""
    a, b = int(a), int(b)
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def imod(a, b):
    """Remainder with the sign of the dividend, matching the C `%` emitted for `imod`."""
    a, b = int(a), int(b)
    return a - b * idiv(a, b)


def _is_device_array(arg):
    """Return True if ``arg`` already lives in device memory.

    cupy arrays and CUDA torch tensors expose ``__cuda_array_interface__``; a
    torch tensor reports its location via ``is_cuda``. Host arrays (numpy, CPU
    torch tensors) return False.
    """
    is_cuda = getattr(arg, "is_cuda", None)
    if is_cuda is not None:
        return bool(is_cuda)
    if getattr(arg, "__cuda_array_interface__", None) is not None:
        return True
    return False


def _device_array_ptr(arg) -> int:
    """Extract the raw device pointer from a GPU array (cupy or torch.cuda).

    Both cupy arrays and CUDA torch tensors expose ``__cuda_array_interface__``;
    torch tensors additionally expose ``data_ptr()``. Returns an integer address.
    """
    data_ptr = getattr(arg, "data_ptr", None)
    if callable(data_ptr):
        pointer = data_ptr()
        if isinstance(pointer, int):
            return pointer
        raise TypeError(f"GPU array data_ptr() returned {type(pointer).__name__}.")
    cai = getattr(arg, "__cuda_array_interface__", None)
    if isinstance(cai, dict):
        data = cai.get("data")
        if isinstance(data, tuple) and len(data) == 2 and isinstance(data[0], int):
            return data[0]
    raise TypeError(
        f"Device-resident execution requires a GPU array exposing "
        f"__cuda_array_interface__ or data_ptr(), got {type(arg).__name__}"
    )


# Evaluation context for shape expressions
_EVAL_GLOBALS = {"idiv": idiv, "imod": imod}

# Pre-compiled regex for _convert_to_python_syntax
_FUNC_CALL_PATTERN = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\(([^()]+)\)")
_PLACEHOLDER_PATTERN = re.compile(
    r"@@@FUNC@@@([a-zA-Z_][a-zA-Z0-9_]*)@@@(.+?)@@@END@@@"
)
_KNOWN_FUNCTIONS = frozenset(
    {"int", "float", "abs", "min", "max", "sum", "len", "idiv", "imod"}
)

# Argument type constants for fast dispatch
_ARG_TYPE_OUTPUT_ARRAY = 0
_ARG_TYPE_OUTPUT_SCALAR = 1
_ARG_TYPE_SHAPE = 2
_ARG_TYPE_USER_ARRAY = 3
_ARG_TYPE_USER_STRUCT = 4
_ARG_TYPE_USER_SCALAR = 5

# Call modes. A single call uses exactly one mode (mixing array kinds is not
# allowed). The mode, combined with whether the artifact is device-resident,
# fully determines the execution path:
#
#   mode      | non-device-resident        | device-resident
#   ----------|----------------------------|-------------------------------
#   NumPyCPU  | host execution (default)   | host->device copy + warning
#   NumPyGPU  | rejected (TypeError)       | zero-copy device execution
#   TorchCPU  | host execution             | host->device copy + warning
#   TorchGPU  | rejected (TypeError)       | zero-copy device execution
_CALL_MODE_NUMPY_CPU = "NumPyCPU"
_CALL_MODE_NUMPY_GPU = "NumPyGPU"
_CALL_MODE_TORCH_CPU = "TorchCPU"
_CALL_MODE_TORCH_GPU = "TorchGPU"

# Modes whose data lives in device memory; these require a device-resident
# artifact, otherwise the call is rejected.
_GPU_CALL_MODES = frozenset({_CALL_MODE_NUMPY_GPU, _CALL_MODE_TORCH_GPU})


def _is_torch_tensor(arg):
    """Return True if ``arg`` is a torch tensor or Parameter (without importing torch)."""
    return any(
        cls.__module__.startswith("torch") and cls.__name__ in ("Tensor", "Parameter")
        for cls in type(arg).__mro__
    )


def _classify_array_kind(arg):
    """Classify a single argument into one of the four call modes."""
    if _is_torch_tensor(arg):
        return (
            _CALL_MODE_TORCH_GPU
            if getattr(arg, "is_cuda", False)
            else _CALL_MODE_TORCH_CPU
        )
    root = type(arg).__module__.split(".", 1)[0]
    if root == "cupy":
        return _CALL_MODE_NUMPY_GPU
    if isinstance(arg, np.ndarray):
        return _CALL_MODE_NUMPY_CPU
    # Any other object exposing the CUDA array interface is a device array.

    if getattr(arg, "__cuda_array_interface__", None) is not None:
        return _CALL_MODE_NUMPY_GPU
    return None


# Pre-cache ctypes.c_int64 for speed
_c_int64 = ctypes.c_int64
_ctypes_cast = ctypes.cast
_ctypes_addressof = ctypes.addressof
_ctypes_byref = ctypes.byref
_ctypes_pointer = ctypes.pointer
_ctypes_c_void_p = ctypes.c_void_p

# Map primitive types to numpy dtypes for fast buffer allocation
_PRIMITIVE_TO_NP_DTYPE = {
    PrimitiveType.Float: np.float32,
    PrimitiveType.Double: np.float64,
    PrimitiveType.Int8: np.int8,
    PrimitiveType.Int16: np.int16,
    PrimitiveType.Int32: np.int32,
    PrimitiveType.Int64: np.int64,
    PrimitiveType.UInt8: np.uint8,
    PrimitiveType.UInt16: np.uint16,
    PrimitiveType.UInt32: np.uint32,
    PrimitiveType.UInt64: np.uint64,
    PrimitiveType.Bool: np.bool_,
    PrimitiveType.Half: np.float16,
    PrimitiveType.BFloat: ml_dtypes.bfloat16,
    PrimitiveType.Float8E4M3: ml_dtypes.float8_e4m3fn,
    PrimitiveType.Float8E5M2: ml_dtypes.float8_e5m2,
}

# Pre-computed dtype map for numpy conversion
_NUMPY_DTYPE_MAP = {
    PrimitiveType.Float: np.float32,
    PrimitiveType.Double: np.float64,
    PrimitiveType.Int8: np.int8,
    PrimitiveType.Int16: np.int16,
    PrimitiveType.Int32: np.int32,
    PrimitiveType.Int64: np.int64,
    PrimitiveType.UInt8: np.uint8,
    PrimitiveType.UInt16: np.uint16,
    PrimitiveType.UInt32: np.uint32,
    PrimitiveType.UInt64: np.uint64,
    PrimitiveType.Bool: np.bool_,
    PrimitiveType.Half: np.float16,
    PrimitiveType.BFloat: ml_dtypes.bfloat16,
    PrimitiveType.Float8E4M3: ml_dtypes.float8_e4m3fn,
    PrimitiveType.Float8E5M2: ml_dtypes.float8_e5m2,
}

# Types whose ctypes arrays numpy cannot view (no PEP 3118 buffer format), read with np.frombuffer instead.
_BUFFER_FORMATLESS = (
    PrimitiveType.Half,
    PrimitiveType.BFloat,
)

_CTYPES_MAP = {
    PrimitiveType.Bool: ctypes.c_bool,
    PrimitiveType.Int8: ctypes.c_int8,
    PrimitiveType.Int16: ctypes.c_int16,
    PrimitiveType.Int32: ctypes.c_int32,
    PrimitiveType.Int64: ctypes.c_int64,
    PrimitiveType.UInt8: ctypes.c_uint8,
    PrimitiveType.UInt16: ctypes.c_uint16,
    PrimitiveType.UInt32: ctypes.c_uint32,
    PrimitiveType.UInt64: ctypes.c_uint64,
    PrimitiveType.Float: ctypes.c_float,
    PrimitiveType.Double: ctypes.c_double,
    # Half and BFloat are 2 bytes, use c_uint16 for raw storage
    PrimitiveType.Half: ctypes.c_uint16,
    PrimitiveType.BFloat: ctypes.c_uint16,
}


def _ml_dtypes_of_torch():
    """Torch's dtypes that NumPy holds only as ml_dtypes, with the integer type of their bits."""
    import torch

    return {
        torch.bfloat16: (ml_dtypes.bfloat16, torch.uint16, np.uint16),
        torch.float8_e4m3fn: (ml_dtypes.float8_e4m3fn, torch.uint8, np.uint8),
        torch.float8_e5m2: (ml_dtypes.float8_e5m2, torch.uint8, np.uint8),
    }


def torch_tensor_to_numpy(tensor) -> np.ndarray:
    """Helper method to convert a torch.tensor to an numpy.ndarray that supports ml_dtypes"""
    found = _ml_dtypes_of_torch().get(tensor.dtype)
    if found is None:
        return tensor.numpy()
    dtype, torch_bits, _ = found
    return tensor.view(dtype=torch_bits).numpy().view(dtype=dtype)


def numpy_to_torch_tensor(array: np.ndarray):
    """Helper method to convert an numpy.ndarray to a torch.tensor that supports ml_dtypes"""
    import torch

    for torch_dtype, (dtype, _, bits) in _ml_dtypes_of_torch().items():
        if array.dtype == dtype:
            return torch.from_numpy(array.view(dtype=bits)).view(dtype=torch_dtype)
    return torch.from_numpy(array)


def _numpy_to_torch_dtype(dtype):
    """The torch dtype of the NumPy or ml_dtypes ``dtype``."""
    import torch

    for torch_dtype, (ml_dtype, _, _) in _ml_dtypes_of_torch().items():
        if np.dtype(dtype) == ml_dtype:
            return torch_dtype
    return torch.from_numpy(np.empty(0, dtype)).dtype


_PRIMITIVE_TO_TORCH_DTYPE_CACHE = None


def _primitive_to_torch_dtype(primitive_type):
    """Map a docc ``PrimitiveType`` to a torch dtype (building the table lazily
    so importing this module never imports torch)."""
    global _PRIMITIVE_TO_TORCH_DTYPE_CACHE
    if _PRIMITIVE_TO_TORCH_DTYPE_CACHE is None:
        import torch

        table = {
            PrimitiveType.Bool: torch.bool,
            PrimitiveType.Int8: torch.int8,
            PrimitiveType.Int16: torch.int16,
            PrimitiveType.Int32: torch.int32,
            PrimitiveType.Int64: torch.int64,
            PrimitiveType.UInt8: torch.uint8,
            PrimitiveType.Float: torch.float32,
            PrimitiveType.Double: torch.float64,
            PrimitiveType.Half: torch.float16,
            PrimitiveType.BFloat: torch.bfloat16,
        }
        # Unsigned 16/32/64 only exist in newer torch; add when present.
        for name, pt in (
            ("uint16", PrimitiveType.UInt16),
            ("uint32", PrimitiveType.UInt32),
            ("uint64", PrimitiveType.UInt64),
        ):
            dt = getattr(torch, name, None)
            if dt is not None:
                table[pt] = dt
        _PRIMITIVE_TO_TORCH_DTYPE_CACHE = table

    dtype = _PRIMITIVE_TO_TORCH_DTYPE_CACHE.get(primitive_type)
    if dtype is None:
        raise TypeError(f"No torch dtype mapping for primitive type {primitive_type}")
    return dtype


def _load_python_module(path):
    """Import the Python module a target generated at ``path``."""
    name = "_docc_module_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load generated module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _flat_view(arr):
    """1-D view of the memory a C pointer to ``arr``'s first element addresses."""
    if arr.flags.c_contiguous or arr.size == 0:
        return arr.reshape(-1)
    itemsize = arr.itemsize
    if any(s < 0 or s % itemsize for s in arr.strides):
        raise TypeError(
            "Python modules require arrays with non-negative strides that are "
            f"multiples of the item size, got strides {arr.strides}"
        )
    span = sum((n - 1) * s for n, s in zip(arr.shape, arr.strides)) // itemsize + 1
    return np.lib.stride_tricks.as_strided(arr, shape=(span,), strides=(itemsize,))


def _reshape_output(arr, dims, compiled_strides, shape_symbol_values):
    """Give a flat output buffer its multi-dimensional shape (and strides)."""
    if not dims or len(dims) == 1:
        return arr
    if compiled_strides:
        try:
            itemsize = arr.itemsize
            byte_strides = tuple(
                int(eval(s, {}, shape_symbol_values)) * itemsize
                for s in compiled_strides
            )
            return np.lib.stride_tricks.as_strided(
                arr, shape=dims, strides=byte_strides
            )
        except:
            pass
    return arr.reshape(dims)


def _enable_crash_reporting(lib):
    """Report crashes of native code: faulthandler prints the Python stack, and the
    runtime library's handler the native stack with the source lines of code compiled
    with debug info (DOCC_DEBUG=build).
    """
    if not faulthandler.is_enabled():
        try:
            faulthandler.enable(all_threads=True)
        except (ValueError, OSError, RuntimeError):
            pass  # stderr is not a file, e.g. in some notebooks
    # getattr avoids Python name-mangling of the dunder-prefixed symbol.
    install = getattr(lib, "__daisy_install_crash_handler", None)
    if install is not None:
        install.argtypes = []
        install.restype = None
        install()


def _float32_like(array):
    """A float32 copy of ``array`` with its strides in elements, which a program specialized on them reads."""
    item = array.dtype.itemsize
    if array.size == 0 or any(stride % item for stride in array.strides):
        return array.astype(np.float32)
    strides = [stride // item for stride in array.strides]
    low = sum(min(0, (n - 1) * s) for n, s in zip(array.shape, strides))
    high = sum(max(0, (n - 1) * s) for n, s in zip(array.shape, strides))
    buffer = np.empty(high - low + 1, np.float32)
    wide = np.lib.stride_tricks.as_strided(
        buffer[-low:], array.shape, [s * buffer.itemsize for s in strides]
    )
    wide[...] = array
    return wide


class CompiledSDFG:
    def __init__(
        self,
        lib_path,
        sdfg,
        shape_sources=None,
        structure_member_info=None,
        output_args=None,
        output_shapes=None,
        output_strides=None,
        device_resident=False,
        sort_output_args=True,
        options: Optional["DoccOptions"] = None,
    ):
        if options is None:
            # Imported here: docc_program imports this module.
            from docc.compiler.docc_program import DoccOptions

            options = DoccOptions()
        target = options.target

        self.lib_path = lib_path
        self.sdfg = sdfg
        self.shape_sources = shape_sources or []
        self.structure_member_info = structure_member_info or {}
        # Targets with their own code generator may produce a Python module instead of a shared library.
        self._pythonic = is_python_module(target)
        func = load_artifact(target, str(lib_path), sdfg.name)
        if func is not None:
            self.lib = None
            self.func = func
        elif self._pythonic:
            self.lib = None
            self.func = getattr(_load_python_module(lib_path), sdfg.name)
        else:
            self.lib = ctypes.CDLL(lib_path)
            self.func = getattr(self.lib, sdfg.name)

        if options.debug_crash_report:
            _enable_crash_reporting(self.lib)

        # Optional per-artifact stream setter, emitted only by GPU (CUDA/ROCm)
        # artifacts. When present, the device call path aims every kernel launch
        # and scratch alloc/free at the caller's current stream, which lets the
        # whole region be captured into a CUDA/HIP graph. Absent on host/CPU artifacts
        # and on binaries built before stream threading (those keep the default
        # stream). getattr-by-string avoids Python name-mangling of the dunder
        # symbol and returns None when the symbol is missing.
        self._set_stream = getattr(self.lib, "__daisy_set_stream", None)
        if self._set_stream is not None:
            self._set_stream.argtypes = [ctypes.c_void_p]
            self._set_stream.restype = None
        # Persistent device output buffers, keyed by (output id, shape, device).
        # Reusing them keeps the output at a stable address (required for graph
        # capture/replay) and removes a device allocation per call.
        self._torch_out_cache = {}
        self.output_args = output_args or []
        if not self.output_args and hasattr(sdfg, "metadata"):
            out_args_str = sdfg.metadata("output_args")
            if out_args_str:
                self.output_args = out_args_str.split(",")

        self.output_shapes = output_shapes or {}
        self.output_strides = output_strides or {}

        # Device residency: set by the DeviceResidentArgPromotion pass when all
        # pointer arguments were promoted to device-resident storage. When active,
        # the compiled function expects device pointers (no host<->device copies at
        # the boundary) and produces device-resident outputs. Communicated
        # explicitly via the constructor (pass return value), not via metadata.
        self.device_resident = bool(device_resident)
        self.device_backend = target if self.device_resident else None
        # Warn at most once per artifact when host inputs must be copied to device.
        self._warned_host_to_device = False

        # Compilation target (e.g. "cuda"/"rocm"/"sequential"). Used to inform,
        # once, when a GPU target ran on the host because device-residency
        # promotion did not apply to this artifact.
        self.target = target
        self._warned_residency_failed = False

        # Whether to sort the output arguments or not. Default is True. This has to be disable for
        # frontends that do not call there output arguments _docc_ret_[i] where [i] is the index.
        # Those frontends have to ensure the correct ordering themselves.
        self._sort_output_args = sort_output_args

        # Cache for ctypes structure definitions
        self._ctypes_structures = {}

        # Set up argument types
        self.arg_names = sdfg.arguments
        self.arg_types = []
        self.arg_sdfg_types = []  # Keep track of original sdfg types
        declarations = sdfg.containers
        for arg_name in sdfg.arguments:
            arg_type = declarations[arg_name]
            self.arg_sdfg_types.append(arg_type)
            ct_type = self._get_ctypes_type(arg_type)
            self.arg_types.append(ct_type)

        if not self._pythonic:
            self.func.argtypes = self.arg_types
            self.func.restype = self._get_ctypes_type(sdfg.return_type)

        # Pre-compute argument classification for fast __call__
        self._precompute_arg_metadata()

    def reset_instrumentation(self) -> None:
        """Discard aggregated region stats collected so far (e.g. a warmup run).

        The instrumentation RTL aggregates every region invocation regardless of
        any external measurement window, so callers reset it before the timed
        region to keep region counts aligned with the measured runs.
        """
        # getattr avoids Python name-mangling of the dunder-prefixed symbol.
        reset = getattr(self.lib, "__daisy_instrumentation_reset_all", None)
        if reset is not None:
            reset()

    def _precompute_arg_metadata(self):
        """Pre-compute argument metadata for fast __call__ dispatch."""
        output_args_set = set(self.output_args)

        # Build shape source lookup: s_idx -> (u_idx, dim_idx)
        # Also pre-compute the shape keys
        self._shape_sources_list = []  # [(s_idx, u_idx, dim_idx, key_str), ...]
        for i, (u_idx, dim_idx) in enumerate(self.shape_sources):
            self._shape_sources_list.append((i, u_idx, dim_idx, f"_s{i}"))

        # Classify each argument using tuple-based info for faster access
        # Each entry is (arg_type, *type_specific_data)
        self._arg_info = []
        user_arg_counter = 0

        # For output ordering (avoid sorting at runtime)
        output_order = []

        for i, arg_name in enumerate(self.arg_names):
            if arg_name in output_args_set:
                # Output argument
                target_type = self.arg_types[i]
                base_type = target_type._type_
                sdfg_type = self.arg_sdfg_types[i]

                # Pre-compute primitive type for return processing
                primitive_type = None
                if isinstance(sdfg_type, Pointer) and sdfg_type.has_pointee_type():
                    pointee = sdfg_type.pointee_type
                    if isinstance(pointee, Scalar):
                        primitive_type = pointee.primitive_type

                if arg_name in self.output_shapes:
                    dims = self.output_shapes[arg_name]
                    # Always compile shape expressions - they may depend on runtime values
                    compiled_dims = []
                    for d in dims:
                        d_str = str(d)
                        expr = self._convert_to_python_syntax(d_str)
                        compiled_dims.append(compile(expr, "<shape>", "eval"))

                    # Pre-compile stride expressions if available
                    compiled_strides = None
                    if arg_name in self.output_strides:
                        compiled_strides = []
                        for s in self.output_strides[arg_name]:
                            expr = self._convert_to_python_syntax(str(s))
                            compiled_strides.append(compile(expr, "<stride>", "eval"))

                    # Get numpy dtype for fast allocation
                    np_dtype = (
                        _PRIMITIVE_TO_NP_DTYPE.get(primitive_type, np.float64)
                        if primitive_type
                        else np.float64
                    )

                    # Tuple: (arg_type, name, base_type, target_type, compiled_dims, compiled_strides, primitive_type, np_dtype)
                    info_idx = len(self._arg_info)
                    self._arg_info.append(
                        (
                            _ARG_TYPE_OUTPUT_ARRAY,
                            arg_name,
                            base_type,
                            target_type,
                            compiled_dims,
                            compiled_strides,
                            primitive_type,
                            np_dtype,
                        )
                    )
                    if self._sort_output_args:
                        output_order.append((int(arg_name.split("_")[-1]), info_idx))
                    else:
                        output_order.append(info_idx)
                else:
                    # Scalar return
                    info_idx = len(self._arg_info)
                    self._arg_info.append(
                        (_ARG_TYPE_OUTPUT_SCALAR, arg_name, base_type, primitive_type)
                    )
                    if self._sort_output_args:
                        output_order.append((int(arg_name.split("_")[-1]), info_idx))
                    else:
                        output_order.append(info_idx)

            elif arg_name.startswith("_s") and arg_name[2:].isdigit():
                # Shape symbol argument - tuple: (arg_type, s_idx, key_str)
                s_idx = int(arg_name[2:])
                self._arg_info.append((_ARG_TYPE_SHAPE, s_idx, f"_s{s_idx}"))
            else:
                # User argument
                sdfg_type = self.arg_sdfg_types[i]
                target_type = self.arg_types[i]
                pointee = (
                    sdfg_type.pointee_type
                    if isinstance(sdfg_type, Pointer) and sdfg_type.has_pointee_type()
                    else None
                )
                if isinstance(pointee, Structure):
                    struct_name = pointee.name
                    struct_class = self._create_ctypes_structure(struct_name)
                    members = self.structure_member_info[struct_name]
                    sorted_members = tuple(
                        sorted(members.items(), key=lambda x: x[1][0])
                    )
                    # Tuple: (arg_type, user_idx, name, struct_class, sorted_members)
                    self._arg_info.append(
                        (
                            _ARG_TYPE_USER_STRUCT,
                            user_arg_counter,
                            arg_name,
                            struct_class,
                            sorted_members,
                        )
                    )
                elif hasattr(target_type, "contents"):
                    # Array user arg - tuple: (arg_type, user_idx, name, target_type)
                    self._arg_info.append(
                        (_ARG_TYPE_USER_ARRAY, user_arg_counter, arg_name, target_type)
                    )
                else:
                    # Scalar user arg - tuple: (arg_type, user_idx, name, target_type)
                    self._arg_info.append(
                        (_ARG_TYPE_USER_SCALAR, user_arg_counter, arg_name, target_type)
                    )
                user_arg_counter += 1

        self._num_user_args = user_arg_counter

        if self._sort_output_args:
            # Pre-sort output order and build position map
            output_order.sort(key=lambda x: x[0])
            self._output_order = tuple(idx for _, idx in output_order)
        else:
            self._output_order = output_order

        # Map from _arg_info index to result position (for O(1) lookup)
        self._output_pos_map = {idx: pos for pos, idx in enumerate(self._output_order)}

        # Arguments whose float type the target does not store, widened to Float (fp_math::FloatWidening): the
        # caller's arrays of their original types are converted at the boundary, by user position and result position.
        widened = self.sdfg.metadata("widened_argument_types")
        widened = json.loads(widened) if widened else {}
        self._widened_inputs = []
        self._widened_results = {}
        for i, info in enumerate(self._arg_info):
            if info[0] == _ARG_TYPE_USER_ARRAY and info[2] in widened:
                self._widened_inputs.append(info[1])
            elif info[0] == _ARG_TYPE_OUTPUT_ARRAY and info[1] in widened:
                primitive = getattr(PrimitiveType, widened[info[1]])
                self._widened_results[self._output_pos_map[i]] = _PRIMITIVE_TO_NP_DTYPE[
                    primitive
                ]

    def _convert_to_python_syntax(self, expr_str):
        result = expr_str

        while True:
            match = _FUNC_CALL_PATTERN.search(result)
            if not match:
                break

            name = match.group(1)
            index = match.group(2)

            if name.lower() in _KNOWN_FUNCTIONS:
                # Use unique delimiters that won't appear in expressions
                placeholder = f"@@@FUNC@@@{name}@@@{index}@@@END@@@"
                result = result[: match.start()] + placeholder + result[match.end() :]
            else:
                result = (
                    result[: match.start()] + f"{name}[{index}]" + result[match.end() :]
                )

        result = _PLACEHOLDER_PATTERN.sub(r"\1(\2)", result)

        return result

    def _create_ctypes_structure(self, struct_name):
        """Create a ctypes Structure class for the given structure name."""
        if struct_name in self._ctypes_structures:
            return self._ctypes_structures[struct_name]

        if struct_name not in self.structure_member_info:
            raise ValueError(f"Structure '{struct_name}' not found in member info")

        # Get member info: {member_name: (index, type)}
        members = self.structure_member_info[struct_name]
        # Sort by index to get correct order
        sorted_members = sorted(members.items(), key=lambda x: x[1][0])

        # Build _fields_ for ctypes.Structure
        fields = []
        for member_name, member_info in sorted_members:
            member_type = member_info[1]
            ct_type = self._get_ctypes_type(member_type)
            fields.append((member_name, ct_type))

        # Create the ctypes Structure class dynamically
        class CStructure(ctypes.Structure):
            _fields_ = fields

        self._ctypes_structures[struct_name] = CStructure
        return CStructure

    def _get_ctypes_type(self, sdfg_type):
        if isinstance(sdfg_type, Scalar):
            return _CTYPES_MAP.get(sdfg_type.primitive_type, ctypes.c_void_p)
        elif isinstance(sdfg_type, Array):
            # Arrays are passed as pointers
            elem_type = _CTYPES_MAP.get(sdfg_type.primitive_type, ctypes.c_void_p)
            return ctypes.POINTER(elem_type)
        elif isinstance(sdfg_type, Pointer):
            # Check if pointee is a Structure
            # Note: has_pointee_type() is guaranteed to exist on Pointer instances from C++ bindings
            if sdfg_type.has_pointee_type():
                pointee = sdfg_type.pointee_type
                if isinstance(pointee, Structure):
                    # Create ctypes structure and return pointer to it
                    struct_class = self._create_ctypes_structure(pointee.name)
                    return ctypes.POINTER(struct_class)
                elif isinstance(pointee, Scalar):
                    elem_type = _CTYPES_MAP.get(pointee.primitive_type, ctypes.c_void_p)
                    return ctypes.POINTER(elem_type)
            return ctypes.c_void_p
        return ctypes.c_void_p

    def _convert_return_value(self, func_result, shape_symbol_values):
        return_type = self.sdfg.return_type

        if isinstance(return_type, Pointer):
            if return_type.has_pointee_type():
                pointee = return_type.pointee_type
                if isinstance(pointee, Scalar):
                    # Pointer to scalar element type - need to determine array size
                    # Get return shape from metadata if available
                    return_shape_str = self.sdfg.metadata("return_shape")
                    if return_shape_str:
                        # Strip brackets (metadata may be "[10,10]" format)
                        return_shape_str = return_shape_str.strip("[]")
                        shape = []
                        for dim_str in return_shape_str.split(","):
                            try:
                                eval_str = self._convert_to_python_syntax(str(dim_str))
                                val = eval(eval_str, _EVAL_GLOBALS, shape_symbol_values)
                                shape.append(int(val))
                            except Exception:
                                # Can't evaluate shape, return raw pointer
                                return func_result

                        # Determine numpy dtype from primitive type
                        dtype = _NUMPY_DTYPE_MAP.get(pointee.primitive_type, np.float64)

                        # Calculate total size
                        total_size = 1
                        for dim in shape:
                            total_size *= dim

                        # Create numpy array from pointer
                        ct_type = _CTYPES_MAP.get(
                            pointee.primitive_type, ctypes.c_double
                        )
                        arr_type = ct_type * total_size
                        # For Half/BFloat, use np.frombuffer since np.ctypeslib.as_array
                        # doesn't support these types (PEP 3118 buffer format limitation)
                        if pointee.primitive_type in _BUFFER_FORMATLESS:
                            byte_size = total_size * np.dtype(dtype).itemsize
                            address = ctypes.cast(func_result, ctypes.c_void_p).value
                            if address is None:
                                raise ValueError(
                                    "Compiled function returned a null pointer"
                                )
                            arr = np.frombuffer(
                                (ctypes.c_char * byte_size).from_address(address),
                                dtype=dtype,
                            ).copy()
                        else:
                            arr = np.ctypeslib.as_array(
                                ctypes.cast(
                                    func_result, ctypes.POINTER(arr_type)
                                ).contents
                            )
                        return arr.reshape(shape)
                    else:
                        # No shape info - try to infer from input shapes
                        # For identity-like operations, the output shape matches input
                        if len(self.shape_sources) > 0 and len(shape_symbol_values) > 0:
                            # Use first input's shape as a fallback
                            shape = []
                            for i in range(len(self.shape_sources)):
                                if f"_s{i}" in shape_symbol_values:
                                    shape.append(shape_symbol_values[f"_s{i}"])

                            if shape:
                                dtype = _NUMPY_DTYPE_MAP.get(
                                    pointee.primitive_type, np.float64
                                )

                                total_size = 1
                                for dim in shape:
                                    total_size *= dim

                                ct_type = _CTYPES_MAP.get(
                                    pointee.primitive_type, ctypes.c_double
                                )
                                arr_type = ct_type * total_size
                                # For Half/BFloat, use np.frombuffer since np.ctypeslib.as_array
                                # doesn't support these types (PEP 3118 buffer format limitation)
                                if pointee.primitive_type in _BUFFER_FORMATLESS:
                                    byte_size = total_size * np.dtype(dtype).itemsize
                                    address = ctypes.cast(
                                        func_result, ctypes.c_void_p
                                    ).value
                                    if address is None:
                                        raise ValueError(
                                            "Compiled function returned a null pointer"
                                        )
                                    arr = np.frombuffer(
                                        (ctypes.c_char * byte_size).from_address(
                                            address
                                        ),
                                        dtype=dtype,
                                    ).copy()
                                else:
                                    arr = np.ctypeslib.as_array(
                                        ctypes.cast(
                                            func_result, ctypes.POINTER(arr_type)
                                        ).contents
                                    )
                                return arr.reshape(shape)

                        # Can't determine shape, return raw pointer
                        return func_result
        elif isinstance(return_type, Scalar):
            return func_result

        return func_result

    def _ensure_device_array(self, arg, keepalive, writebacks):
        """Return a device array for ``arg``, copying host inputs to the device.

        Device-resident artifacts consume raw device pointers. For backwards
        compatibility, callers may still pass host arrays (numpy arrays or CPU
        torch tensors); these are copied to the device here and a one-time
        performance warning is emitted. Device arrays are returned unchanged.

        The copied device array is appended to ``keepalive`` so it outlives the
        call, and the ``(host, device)`` pair is recorded in ``writebacks`` so
        that in-place writes (e.g. output arguments) are mirrored back to the
        original host array after execution.
        """
        if _is_device_array(arg):
            return arg

        cupy = import_cupy_for_target(self.target)

        host = arg
        # Convert a CPU torch tensor to numpy first; cupy.asarray handles numpy.
        if hasattr(host, "detach") and hasattr(host, "numpy"):
            host = torch_tensor_to_numpy(host.detach())
        device_arg = cupy.asarray(host)
        keepalive.append(device_arg)
        writebacks.append((arg, device_arg))

        if not self._warned_host_to_device:
            self._warned_host_to_device = True
            warn_host_to_device_copies(self.device_backend or "cuda")

        return device_arg

    def _point_at_current_stream(self, torch_device):
        """Aim this artifact's kernel launches and scratch alloc/free at torch's
        current stream.

        During HIP/CUDA-graph capture torch sets ``current_stream`` to the
        capture stream, so doing this right before the call makes the whole
        region record into the graph instead of running (and stalling the host)
        on the default stream. No-op for artifacts without the stream setter.

        Torch is only consulted when the caller passes torch device tensors.
        Otherwise the default stream is used: initializing torch's CUDA/HIP
        context here would load a second (bundled) HIP/HSA runtime next to the
        one the artifact links against, which corrupts later HIP calls.
        """
        if self._set_stream is None:
            return
        stream = 0
        if torch_device is not None:
            try:
                import torch

                stream = torch.cuda.current_stream(torch_device).cuda_stream
            except Exception:
                stream = 0
        self._set_stream(_ctypes_c_void_p(stream))

    def _get_persistent_torch_output(self, key_id, size, dims, primitive_type, device):
        """Return a reusable torch output buffer for ``(key_id, dims, device)``.

        The buffer comes from torch's caching allocator (capture-aware) and is
        reused across calls so the output address is stable for graph replay and
        no allocation happens on the hot path.
        """
        import torch

        cache_key = (key_id, tuple(dims), device)
        buf = self._torch_out_cache.get(cache_key)
        if buf is None:
            buf = torch.empty(
                size, dtype=_primitive_to_torch_dtype(primitive_type), device=device
            )
            self._torch_out_cache[cache_key] = buf
        return buf

    def _call_device(self, *args):
        """Execute with device-resident arguments (cupy / torch.cuda).

        Inputs are passed as raw device pointers and output arrays are allocated
        on the device, so no host<->device copies happen at the call boundary.
        Outputs are returned as cupy arrays (zero-copy interoperable with torch
        via DLPack / __cuda_array_interface__).
        """
        cupy = import_cupy_for_target(self.target)

        _eval = eval
        _GLOBALS = _EVAL_GLOBALS
        # 1. Build shape_symbol_values from shape sources
        shape_symbol_values = {}
        for s_idx, u_idx, dim_idx, key in self._shape_sources_list:
            if u_idx < len(args):
                shape_symbol_values[key] = args[u_idx].shape[dim_idx]

        # 2. Process arguments
        converted_args = []
        keepalive = []  # keep device buffers / ctypes scalars alive
        writebacks = []  # (host_arg, device_arg) for host inputs copied to device
        return_buffers = []  # (buf, size, dims, compiled_strides, primitive_type)
        # Track whether the caller supplied device arrays. When all array inputs
        # are host arrays (numpy / CPU torch), the caller works in host space and
        # expects host outputs, so device output buffers are copied back to host.
        any_device_input = False

        # When the caller works in torch-CUDA space, allocate outputs from torch's
        # capture-aware caching allocator and reuse them across calls. cupy
        # callers keep the previous per-call cupy allocation.
        torch_out_device = None
        for a in args:
            if _is_torch_tensor(a) and getattr(a, "is_cuda", False):
                torch_out_device = a.device
                break

        for info in self._arg_info:
            arg_type = info[0]

            if arg_type == _ARG_TYPE_OUTPUT_ARRAY:
                target_type = info[3]
                compiled_dims = info[4]
                compiled_strides = info[5]
                np_dtype = info[7]

                size = 1
                dims = []
                for code in compiled_dims:
                    d = int(_eval(code, _GLOBALS, shape_symbol_values))
                    dims.append(d)
                    size *= d

                if torch_out_device is not None:
                    buf = self._get_persistent_torch_output(
                        id(info), size, dims, info[6], torch_out_device
                    )
                    ptr = buf.data_ptr()
                else:
                    buf = cupy.empty(size, dtype=np_dtype)
                    ptr = int(buf.data.ptr)
                keepalive.append(buf)
                return_buffers.append((buf, size, dims, compiled_strides, info[6]))
                converted_args.append(_ctypes_cast(ptr, target_type))

            elif arg_type == _ARG_TYPE_OUTPUT_SCALAR:
                base_type = info[2]
                primitive_type = info[3]
                buf = base_type()
                keepalive.append(buf)
                return_buffers.append((buf, 1, None, None, primitive_type))
                converted_args.append(_ctypes_byref(buf))

            elif arg_type == _ARG_TYPE_SHAPE:
                converted_args.append(_c_int64(shape_symbol_values.get(info[2], 0)))

            elif arg_type == _ARG_TYPE_USER_ARRAY:
                arg = args[info[1]]
                shape_symbol_values[info[2]] = arg
                if _is_device_array(arg):
                    any_device_input = True
                arg = self._ensure_device_array(arg, keepalive, writebacks)
                device_ptr = _device_array_ptr(arg)
                if device_ptr is None:
                    raise TypeError("Device array does not expose a raw pointer.")
                converted_args.append(_ctypes_cast(device_ptr, cast(Any, info[3])))

            elif arg_type == _ARG_TYPE_USER_STRUCT:
                raise NotImplementedError(
                    "Structure arguments are not supported for device-resident "
                    "execution."
                )

            else:  # _ARG_TYPE_USER_SCALAR
                arg = args[info[1]]
                shape_symbol_values[info[2]] = arg
                converted_args.append(info[3](arg))

        # 3. Call the function
        if self._set_stream is not None:
            self._point_at_current_stream(torch_out_device)
        func_result = self.func(*converted_args)

        # 3b. Mirror device results back into host inputs that were copied to the
        # device, so in-place writes (e.g. output arguments) are visible to the
        # caller. Read-only inputs are unchanged and copy back identically.
        for host_arg, device_arg in writebacks:
            host_view = cupy.asnumpy(device_arg)
            if isinstance(host_arg, np.ndarray):
                np.copyto(host_arg, host_view.reshape(host_arg.shape))
            elif hasattr(host_arg, "copy_"):  # torch CPU tensor
                host_arg.copy_(
                    numpy_to_torch_tensor(host_view.reshape(tuple(host_arg.shape)))
                )

        # 4. Process returns using pre-sorted order
        if not return_buffers:
            return None

        # Host callers get host (numpy) outputs; device callers get cupy outputs.
        host_mode = not any_device_input

        num_outputs = len(return_buffers)
        results: list[Any] = [None] * num_outputs

        buf_idx = 0
        for i, info in enumerate(self._arg_info):
            arg_type = info[0]
            if arg_type not in (_ARG_TYPE_OUTPUT_ARRAY, _ARG_TYPE_OUTPUT_SCALAR):
                continue

            result_pos = self._output_pos_map[i]
            buf, size, dims, compiled_strides, primitive_type = return_buffers[buf_idx]
            buf_idx += 1

            if arg_type == _ARG_TYPE_OUTPUT_SCALAR:
                results[result_pos] = buf.value
            else:
                arr = buf
                if dims and len(dims) > 1:
                    arr = arr.reshape(dims)
                if host_mode:
                    arr = cupy.asnumpy(arr)
                results[result_pos] = arr

        if len(results) == 1:
            return results[0]
        return tuple(results) if results else None

    def _resolve_call_mode(self, args):
        """Classify the call's array arguments into exactly one call mode.

        All array arguments must be the same kind; mixing numpy / cupy / CPU
        torch / CUDA torch arrays in a single call is rejected. Calls without any
        array argument default to ``NumPyCPU`` (host execution).
        """
        modes = set()
        for info in self._arg_info:
            arg_type = info[0]
            if arg_type == _ARG_TYPE_USER_ARRAY or arg_type == _ARG_TYPE_USER_STRUCT:
                kind = _classify_array_kind(args[info[1]])
                if kind is not None:
                    modes.add(kind)

        if not modes:
            return _CALL_MODE_NUMPY_CPU
        if len(modes) > 1:
            raise TypeError(
                "Mixed array kinds are not allowed in a single call; every array "
                f"argument must be the same kind, but got {sorted(modes)}. "
                "Provide all inputs (and outputs) as one of: numpy arrays, cupy "
                "arrays, CPU torch tensors, or CUDA torch tensors."
            )
        return next(iter(modes))

    def __call__(self, *args):
        """Execute the compiled artifact, dispatching by call mode.

        Exactly one call mode is allowed per call (no mixing of array kinds).
        GPU modes (cupy / CUDA torch) require a device-resident artifact; host
        modes (numpy / CPU torch) run on the device with a one-time performance
        warning when the artifact is device-resident, otherwise on the host.
        """
        mode = self._resolve_call_mode(args)

        if mode in _GPU_CALL_MODES and not self.device_resident:
            raise TypeError(
                f"{mode} arguments were provided, but this artifact is not "
                "device-resident. GPU arrays can only be used with a "
                "device-resident artifact (a fully-offloadable kernel compiled "
                "for a GPU target). Provide host arrays (numpy arrays or CPU "
                "torch tensors) instead."
            )

        # Device-resident artifacts consume/produce device pointers directly.
        # Host inputs are copied to the device inside _call_device (with a
        # one-time warning); device inputs are consumed zero-copy.
        if self.device_resident:
            if not self._widened_inputs and not self._widened_results:
                return self._call_device(*args)
            return self._call_widened(self._call_device, args)

        # Host execution path. CPU torch tensors are converted to numpy views so
        # the ctypes boundary can take their data pointer.
        # Inform once when a GPU target falls back to host execution because the
        # device-residency optimization did not apply to this artifact.
        if self.target in ("cuda", "rocm") and not self._warned_residency_failed:
            self._warned_residency_failed = True
            warn_device_residency_failed(self.target)

        if mode == _CALL_MODE_TORCH_CPU:
            args = tuple(
                (
                    torch_tensor_to_numpy(a.detach().cpu().contiguous())
                    if _is_torch_tensor(a)
                    else a
                )
                for a in args
            )
        call = self._call_python if self._pythonic else self._call_host
        if not self._widened_inputs and not self._widened_results:
            return call(*args)
        return self._call_widened(call, args)

    def _call_widened(self, call, args):
        """``call`` with the widened arguments (see __init__) in float32, written back into the caller's arrays, which the
        program may update, and the widened results in their original types. NumPy arrays and torch tensors, on any
        device, are converted; CuPy has no such types to convert. A Python module takes the caller's arrays as they are
        and converts them itself, as it may keep arguments across calls by their arrays.
        """
        args = list(args)
        written = []
        for position in [] if self._pythonic else self._widened_inputs:
            arg = args[position]
            if isinstance(arg, np.ndarray) and arg.dtype != np.float32:
                wide = _float32_like(arg)
                written.append((arg, wide))
                args[position] = wide
            elif _is_torch_tensor(arg):
                torch_arg = cast(Any, arg)
                if not torch_arg.is_floating_point() or torch_arg.element_size() >= 4:
                    continue
                import torch

                wide = torch_arg.detach().to(torch.float32).contiguous()
                written.append((arg, wide))
                args[position] = wide
        result = call(*args)
        for arg, wide in written:
            if isinstance(arg, np.ndarray):
                np.copyto(arg, wide, casting="unsafe")
            else:
                arg.detach().copy_(wide)
        if not self._widened_results:
            return result
        results = list(result) if isinstance(result, tuple) else [result]
        for position, dtype in self._widened_results.items():
            value = results[position]
            if _is_torch_tensor(value):
                results[position] = value.to(_numpy_to_torch_dtype(dtype))
            elif isinstance(value, np.ndarray) or np.isscalar(value):
                results[position] = np.asarray(value).astype(dtype)
        return tuple(results) if isinstance(result, tuple) else results[0]

    def _call_host(self, *args):
        # Ultra-fast path using pre-computed tuple-based argument info
        # Local variable caching for speed
        _eval = eval
        _GLOBALS = _EVAL_GLOBALS
        _np_empty = np.empty

        # 1. Build shape_symbol_values from shape sources (pre-computed list)
        shape_symbol_values = {}
        for s_idx, u_idx, dim_idx, key in self._shape_sources_list:
            if u_idx < len(args):
                shape_symbol_values[key] = args[u_idx].shape[dim_idx]

        # 2. Process arguments using tuple-based dispatch
        converted_args = []
        structure_refs = (
            []
        )  # Keep refs alive (includes numpy arrays for output buffers)
        return_buffers = (
            []
        )  # List of (np_arr, size, dims, compiled_strides, primitive_type)
        # Structs whose scalar members must be copied back into the Python
        # object after the call: (python_obj, c_struct, sorted_members).
        struct_writebacks = []

        for info in self._arg_info:
            arg_type = info[0]

            if arg_type == _ARG_TYPE_OUTPUT_ARRAY:
                # info = (type, name, base_type, target_type, compiled_dims, compiled_strides, primitive_type, np_dtype)
                target_type = info[3]
                compiled_dims = info[4]
                compiled_strides = info[5]
                np_dtype = info[7]

                # Evaluate size from compiled code objects
                size = 1
                dims = []
                for code in compiled_dims:
                    d = int(_eval(code, _GLOBALS, shape_symbol_values))
                    dims.append(d)
                    size *= d

                # Use numpy for fast allocation (much faster than ctypes)
                buf_arr = _np_empty(size, dtype=np_dtype)
                structure_refs.append(buf_arr)  # Keep alive
                return_buffers.append((buf_arr, size, dims, compiled_strides, info[6]))
                # Get pointer directly from numpy array interface
                ptr = buf_arr.ctypes.data
                converted_args.append(_ctypes_cast(ptr, target_type))

            elif arg_type == _ARG_TYPE_OUTPUT_SCALAR:
                # info = (type, name, base_type, primitive_type)
                base_type = info[2]
                primitive_type = info[3]
                buf = base_type()
                structure_refs.append(buf)
                return_buffers.append((buf, 1, None, None, primitive_type))
                converted_args.append(_ctypes_byref(buf))

            elif arg_type == _ARG_TYPE_SHAPE:
                # info = (type, s_idx, key_str)
                converted_args.append(_c_int64(shape_symbol_values.get(info[2], 0)))

            elif arg_type == _ARG_TYPE_USER_ARRAY:
                # info = (type, user_idx, name, target_type)
                user_idx = info[1]
                arg = args[user_idx]
                shape_symbol_values[info[2]] = arg  # For indirect access
                # Direct pointer access - faster than data_as()
                converted_args.append(_ctypes_cast(arg.ctypes.data, info[3]))

            elif arg_type == _ARG_TYPE_USER_STRUCT:
                # info = (type, user_idx, name, struct_class, sorted_members)
                arg = args[info[1]]
                shape_symbol_values[info[2]] = arg
                struct_class = info[3]
                struct_values = {}
                for m in info[4]:
                    member_name = m[0]
                    if not hasattr(arg, member_name):
                        continue
                    member_value = getattr(arg, member_name)
                    member_type = m[1][1]
                    if isinstance(member_value, np.ndarray):
                        # Array member: pass the data pointer (struct-of-arrays).
                        struct_values[member_name] = member_value.ctypes.data_as(
                            self._get_ctypes_type(member_type)
                        )
                    else:
                        struct_values[member_name] = member_value
                c_struct = struct_class(**struct_values)
                structure_refs.append(c_struct)
                converted_args.append(_ctypes_pointer(c_struct))
                # Record for scalar-member write-back after the call.
                struct_writebacks.append((arg, c_struct, info[4]))

            else:  # _ARG_TYPE_USER_SCALAR
                # info = (type, user_idx, name, target_type)
                arg = args[info[1]]
                shape_symbol_values[info[2]] = arg
                converted_args.append(info[3](arg))

        # 3. Call the function
        func_result = self.func(*converted_args)

        # 3b. Copy scalar struct members modified in-place back into the Python
        # object. Array members share the numpy buffer via their data pointer,
        # but scalar members are passed by value and must be mirrored back so
        # writes like `domain.dtcourant = ...` are visible to the caller.
        for py_obj, c_struct, sorted_members in struct_writebacks:
            for m in sorted_members:
                member_name = m[0]
                if isinstance(m[1][1], Pointer):
                    continue  # array member: written in place via the pointer
                if hasattr(py_obj, member_name):
                    setattr(py_obj, member_name, getattr(c_struct, member_name))

        # 4. Process returns using pre-sorted order
        if not return_buffers:
            if func_result is not None:
                return self._convert_return_value(func_result, shape_symbol_values)
            return None

        # return_buffers: [(np_arr_or_ctypes_scalar, size, dims, compiled_strides, primitive_type), ...]
        num_outputs = len(return_buffers)
        results: list[Any] = [None] * num_outputs

        buf_idx = 0
        for i, info in enumerate(self._arg_info):
            arg_type = info[0]
            if arg_type not in (_ARG_TYPE_OUTPUT_ARRAY, _ARG_TYPE_OUTPUT_SCALAR):
                continue

            result_pos = self._output_pos_map[i]
            buf, size, dims, compiled_strides, primitive_type = return_buffers[buf_idx]
            buf_idx += 1

            if arg_type == _ARG_TYPE_OUTPUT_SCALAR:
                # Scalar - buf is a ctypes scalar
                results[result_pos] = buf.value
            else:
                # Array - buf is already a numpy array
                results[result_pos] = _reshape_output(
                    buf, dims, compiled_strides, shape_symbol_values
                )

        if len(results) == 1:
            return results[0]
        return tuple(results) if results else None

    def _call_python(self, *args):
        """Execute a Python module; pointers are passed as flat NumPy views."""
        shape_symbol_values = {}
        for s_idx, u_idx, dim_idx, key in self._shape_sources_list:
            if u_idx < len(args):
                shape_symbol_values[key] = args[u_idx].shape[dim_idx]

        call_args = []
        outputs = []  # (arg_info index, buffer, dims, compiled_strides)
        for i, info in enumerate(self._arg_info):
            arg_type = info[0]
            if arg_type == _ARG_TYPE_OUTPUT_ARRAY:
                dims = [
                    int(eval(code, _EVAL_GLOBALS, shape_symbol_values))
                    for code in info[4]
                ]
                buf = np.empty(int(np.prod(dims)), dtype=info[7])
                outputs.append((i, buf, dims, info[5]))
                call_args.append(buf)
            elif arg_type == _ARG_TYPE_OUTPUT_SCALAR:
                dtype = _PRIMITIVE_TO_NP_DTYPE.get(info[3]) or np.dtype(info[2])
                buf = np.zeros(1, dtype=dtype)
                outputs.append((i, buf, None, None))
                call_args.append(buf)
            elif arg_type == _ARG_TYPE_SHAPE:
                call_args.append(shape_symbol_values.get(info[2], 0))
            elif arg_type == _ARG_TYPE_USER_ARRAY:
                arg = args[info[1]]
                shape_symbol_values[info[2]] = arg
                call_args.append(_flat_view(arg))
            elif arg_type == _ARG_TYPE_USER_STRUCT:
                raise NotImplementedError(
                    "Structure arguments are not supported by Python modules"
                )
            else:  # _ARG_TYPE_USER_SCALAR
                arg = args[info[1]]
                shape_symbol_values[info[2]] = arg
                # Convert like the ctypes boundary does, e.g. wrapping out-of-range integers.
                call_args.append(info[3](arg).value)

        func_result = self.func(*call_args)

        if not outputs:
            if isinstance(func_result, np.generic):
                return func_result.item()
            if isinstance(func_result, np.ndarray):
                shape = self.get_return_shape(*args)
                if shape is not None:
                    return func_result.reshape(shape)
            return func_result

        results: list[Any] = [None] * len(outputs)
        for i, buf, dims, compiled_strides in outputs:
            if dims is None:
                result = buf[0].item()
            else:
                result = _reshape_output(
                    buf, dims, compiled_strides, shape_symbol_values
                )
            results[self._output_pos_map[i]] = result

        if len(results) == 1:
            return results[0]
        return tuple(results)

    def get_return_shape(self, *args):
        shape_str = self.sdfg.metadata("return_shape")
        if not shape_str:
            return None

        shape_exprs = shape_str.split(",")

        # Reconstruct shape values
        shape_values = {}
        for i, (arg_idx, dim_idx) in enumerate(self.shape_sources):
            arg = args[arg_idx]
            if np is not None and isinstance(arg, np.ndarray):
                val = arg.shape[dim_idx]
                shape_values[f"_s{i}"] = val

        # Add scalar arguments to shape_values
        # We assume the first len(args) arguments in sdfg.arguments correspond to the user arguments
        if hasattr(self.sdfg, "arguments"):
            for arg_name, arg_val in zip(self.sdfg.arguments, args):
                if isinstance(arg_val, (int, np.integer)):
                    shape_values[arg_name] = int(arg_val)

        evaluated_shape = []
        for expr in shape_exprs:
            # Simple evaluation using eval with shape_values
            # Warning: eval is unsafe, but here expressions come from our compiler
            try:
                val = eval(expr, _EVAL_GLOBALS, shape_values)
                evaluated_shape.append(int(val))
            except Exception:
                return None

        return tuple(evaluated_shape)
