"""Read, validate and query daisy RTL instrumentation traces.

The RTL library (``rtl/src/instrumentation.cpp``) emits a Chrome-trace subset
extended with docc-specific metadata. This module loads such a trace, validates
it against the bundled JSON schema (``daisy_trace.schema.json``) and exposes a
typed, queryable :class:`Trace` object.

Two trace shapes exist, selected at capture time by ``__DAISY_INSTRUMENTATION_MODE``:

* per-invocation (``cat == "region,daisy"``) — one event per region entry/exit,
  with ``metrics`` a flat ``{counter: int}`` map.
* aggregated (``cat == "aggregated_region,daisy"``) — one event per region with
  Welford statistics per counter plus a ``runtime`` stat block.

Example::

    from docc.benchmarks import Trace

    trace = Trace.load("daisy_trace.json")
    for region in trace.regions:
        print(region.name, region.runtime_mean_us)

    hot = trace.filter(target_type="CUDA")
"""

from __future__ import annotations

import copy
import ctypes
import enum
import functools
import json
import os
import sys
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union, cast

__all__ = [
    "Trace",
    "TraceRegion",
    "LoopInfo",
    "SourcePos",
    "SourceRange",
    "MetricStat",
    "TraceValidationError",
    "validate",
    "PER_INVOCATION_CAT",
    "AGGREGATED_CAT",
    "STATIC_PREFIX",
    "reset_instrumentation",
    "start_instrumentation",
    "stop_instrumentation",
    "instrumentation_enabled",
    "dump_instrumentation",
    "ensure_instrumentation_ready",
    "try_ensure_instrumentation_ready",
    "instrumentation_is_ready",
    "instrumentation_error",
    "InstrumentationNotReady",
    "CounterStatus",
    "CounterTargetStatus",
    "counter_status",
    "total_stats",
    "RtlTotalStats",
    "GpuRegion",
    "configure_rtl_compiler_env",
]

PER_INVOCATION_CAT = "region,daisy"
AGGREGATED_CAT = "aggregated_region,daisy"
STATIC_PREFIX = "static:::"
_RUNTIME_KEY = "runtime"

_SCHEMA_FILENAME = "daisy_trace.schema.json"


# --- Runtime control of the instrumentation RTL -----------------------------
#
# libdaisy_rtl is now linked as dynamic lib, so it defaults to shared global state per process.

_RTL_RESET_SYMBOL = "__daisy_instrumentation_reset_all"
_RTL_START_SYMBOL = "__daisy_instrumentation_start"
_RTL_STOP_SYMBOL = "__daisy_instrumentation_stop"
_RTL_IS_ENABLED_SYMBOL = "__daisy_instrumentation_is_enabled"
_RTL_MODE_SYMBOL = "__daisy_instrumentation_mode"
_RTL_DUMP_SYMBOL = "__daisy_instrumentation_dump"
_RTL_IS_READY_SYMBOL = "__daisy_instrumentation_is_ready"
_RTL_ERROR_SYMBOL = "__daisy_instrumentation_error"
_RTL_COUNTER_STATUS_SYMBOL = "__daisy_instrumentation_counter_status"


def _rtl_lib_names() -> tuple[str, str]:
    """(exact filename, glob) for the RTL on the current platform."""
    if sys.platform == "darwin":
        return "libdaisy_rtl.dylib", "libdaisy_rtl*.dylib"
    if sys.platform.startswith("win"):
        return "daisy_rtl.dll", "daisy_rtl*.dll"
    # Match the plain name and, defensively, any soname-versioned file.
    return "libdaisy_rtl.so", "libdaisy_rtl.so*"


def _candidate_lib_dirs() -> List[Path]:
    dirs: List[Path] = []
    # Authoritative: the native driver's own library search paths, reconstructed
    # from the extension module's on-disk location (DefaultDoccPaths). This is the
    # exact set of directories the compiler uses to link against libdaisy_rtl.
    try:
        from docc.sdfg._sdfg import _default_library_paths  # noqa: PLC0415

        for p in _default_library_paths():
            dirs.append(Path(p))
    except Exception:
        pass

    # Only when the native resolver yields nothing do we fall back to the dynamic
    # linker's own search path (LD_LIBRARY_PATH / DYLD_LIBRARY_PATH). When we do
    # have authoritative paths, the loader would search these anyway, so adding
    # them here is redundant.
    if not dirs:
        env_var = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        for entry in os.environ.get(env_var, "").split(os.pathsep):
            if entry:
                dirs.append(Path(entry))

    # De-duplicate while preserving order.
    seen = set()
    unique: List[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _candidate_include_dirs() -> List[Path]:
    """RTL header search dirs, from the same DefaultDoccPaths as the libraries."""
    dirs: List[Path] = []
    try:
        from docc.sdfg._sdfg import _default_include_paths  # noqa: PLC0415

        for p in _default_include_paths():
            dirs.append(Path(p))
    except Exception:
        pass

    seen = set()
    unique: List[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _prepend_env_paths(env_var: str, new_paths: Sequence[Path]) -> None:
    """Prepend paths to a ``os.pathsep``-separated env var, without duplicates."""
    existing = [e for e in os.environ.get(env_var, "").split(os.pathsep) if e]
    seen = set(existing)
    prepend = [str(p) for p in new_paths if str(p) and str(p) not in seen]
    if not prepend:
        return
    os.environ[env_var] = os.pathsep.join(prepend + existing)


def configure_rtl_compiler_env() -> None:
    """Make the packaged daisy RTL findable by out-of-process compiler invocations.

    Points a compiler and loader at the RTL that ships with this docc install (resolved via DefaultDoccPaths)
    so no global RTL installation is required. Idempotent; safe to call repeatedly.
    """
    include_dirs = _candidate_include_dirs()
    lib_dirs = _candidate_lib_dirs()

    if include_dirs:
        _prepend_env_paths("CPLUS_INCLUDE_PATH", include_dirs)
        _prepend_env_paths("CPATH", include_dirs)

    if lib_dirs:
        # LIBRARY_PATH: link-time -ldaisy_rtl resolution.
        # LD_LIBRARY_PATH: runtime load of libdaisy_rtl.so by the built binary.
        _prepend_env_paths("LIBRARY_PATH", lib_dirs)
        loader_var = (
            "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        )
        _prepend_env_paths(loader_var, lib_dirs)


def _find_rtl_lib() -> Optional[Path]:
    """Locate the packaged shared RTL, or None when statically linked."""
    override = os.environ.get("DAISY_RTL_LIB")
    if override:
        p = Path(override)
        return p if p.is_file() else None

    exact, pattern = _rtl_lib_names()
    for d in _candidate_lib_dirs():
        if not d.is_dir():
            continue
        exact_path = d / exact
        if exact_path.is_file():
            return exact_path
        matches = sorted(d.glob(pattern))
        if matches:
            return matches[0]
    return None


@functools.lru_cache(maxsize=1)
def _rtl_lib() -> Optional[ctypes.CDLL]:
    """Load the shared RTL once; None if it is not a shared build."""
    path = _find_rtl_lib()
    if path is None:
        return None
    try:
        return ctypes.CDLL(str(path))
    except OSError:
        return None


def reset_instrumentation() -> None:
    """Discard aggregated region stats so only post-reset runs are recorded.

    Harnesses call this after an untimed warmup. With a shared RTL there is one
    process-global instance, so a single reset covers every artifact; otherwise
    it falls back to resetting each statically-linked artifact individually.
    """
    lib = _rtl_lib()
    if lib is not None:
        try:
            # Subscript access bypasses ctypes' dunder-name guard.
            reset = lib[_RTL_RESET_SYMBOL]
        except (AttributeError, KeyError, ValueError):
            reset = None
        if reset is not None:
            reset.restype = None
            reset.argtypes = []
            reset()
            return


def _rtl_void_call(symbol: str) -> bool:
    """Invoke a no-argument, void RTL entry point; return True if it ran."""
    lib = _rtl_lib()
    if lib is None:
        return False
    try:
        # Subscript access bypasses ctypes' dunder-name guard.
        fn = lib[symbol]
    except (AttributeError, KeyError, ValueError):
        return False
    fn.restype = None
    fn.argtypes = []
    fn()
    return True


def start_instrumentation() -> None:
    """Globally (re-)enable measurement in the shared RTL.

    Undoes :func:`stop_instrumentation`. With a shared RTL there is one
    process-global instance, so this re-enables measurement for every artifact at
    once. No-op when the RTL is statically linked (no queryable shared instance).
    """
    _rtl_void_call(_RTL_START_SYMBOL)


def stop_instrumentation() -> None:
    """Globally disable measurement in the shared RTL.

    While stopped, region enter/exit and metric calls are no-ops, so no runtime or
    counter samples accumulate; registration is untouched. Call
    :func:`start_instrumentation` to resume. No-op when statically linked.
    """
    _rtl_void_call(_RTL_STOP_SYMBOL)


def instrumentation_enabled() -> Optional[bool]:
    """Whether measurement is currently enabled, or None if not queryable.

    Returns None when the RTL is statically linked (no shared instance to query).
    """
    lib = _rtl_lib()
    if lib is None:
        return None
    try:
        fn = lib[_RTL_IS_ENABLED_SYMBOL]
    except (AttributeError, KeyError, ValueError):
        return None
    fn.restype = ctypes.c_bool
    fn.argtypes = []
    return bool(fn())


def instrumentation_mode() -> Optional[str]:
    """Query the current instrumentation mode, or None if not queryable.

    Returns None when the RTL is statically linked (no shared instance to query).
    """
    lib = _rtl_lib()
    if lib is None:
        return None
    try:
        fn = lib[_RTL_MODE_SYMBOL]
    except (AttributeError, KeyError, ValueError):
        return None
    fn.restype = ctypes.c_int
    fn.argtypes = []
    return "trace" if int(fn()) == 0 else "aggregate"


def dump_instrumentation() -> bool:
    """Write the trace file of the shared RTL now; return True if it was written.

    The trace is otherwise only written at normal interpreter exit. Call this
    before a process ends without running exit handlers, e.g. forked
    ``multiprocessing`` workers, which leave via ``os._exit``. Returns False when
    the RTL is statically linked, not ready, or the trace could not be written.
    """
    lib = _rtl_lib()
    if lib is None:
        return False
    try:
        fn = lib[_RTL_DUMP_SYMBOL]
    except (AttributeError, KeyError, ValueError):
        return False
    fn.restype = ctypes.c_bool
    fn.argtypes = []
    return bool(fn())


class InstrumentationNotReady(RuntimeError):
    """Raised when the daisy RTL cannot be loaded or cannot measure."""


def _rtl_symbol(symbol: str, restype: Any, argtypes: Sequence[Any] = ()) -> Any:
    """Return an RTL entry point, or None if the shared RTL or the symbol is missing."""
    lib = _rtl_lib()
    if lib is None:
        return None
    try:
        # Subscript access bypasses ctypes' dunder-name guard.
        fn = lib[symbol]
    except (AttributeError, KeyError, ValueError):
        return None
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


def instrumentation_is_ready() -> Optional[bool]:
    """Whether the shared RTL can measure, or None if there is no shared RTL.

    The RTL is ready when PAPI is loaded and initialized (``__DAISY_PAPI_VERSION``
    matches the library) and all requested events (``__DAISY_INSTRUMENTATION_EVENTS*``)
    exist. The first call to the RTL initializes it and reads this configuration
    from the environment, so later changes to it have no effect. Instrumented code
    aborts the process when it runs while the RTL is not ready.
    """
    fn = _rtl_symbol(_RTL_IS_READY_SYMBOL, ctypes.c_bool)
    if fn is None:
        return None
    return bool(fn())


def instrumentation_error() -> Optional[str]:
    """Why the shared RTL is not ready, or None if it is ready or not queryable."""
    fn = _rtl_symbol(_RTL_ERROR_SYMBOL, ctypes.c_char_p)
    if fn is None:
        return None
    error = fn()
    return error.decode(errors="replace") if error is not None else None


def _instrumentation_not_ready_reason() -> Optional[str]:
    """Initialize the shared RTL; return why it cannot measure, or None if it is ready."""
    if _rtl_lib() is None:
        return (
            "Could not locate or load libdaisy_rtl; set DAISY_RTL_LIB or ensure "
            "the shared RTL is on the library search path."
        )
    ready = instrumentation_is_ready()
    if ready is None:
        return f"RTL is missing the {_RTL_IS_READY_SYMBOL} entry point."
    if not ready:
        return f"Instrumentation runtime not ready: {instrumentation_error()}"
    return None


def ensure_instrumentation_ready() -> None:
    """Eagerly load and initialize the daisy RTL instrumentation library.

    Some counter backends (notably ROCm) must be initialized before the
    application under measurement sets up its own runtime, otherwise the counters
    are unavailable. Loading the shared RTL and calling a native entry point forces
    construction of the process-global instrumentation state, which readies the
    underlying PAPI/ROCm libraries now instead of lazily on the first measured
    region.

    Raises :class:`InstrumentationNotReady` if the shared RTL cannot be located or
    loaded, or if it cannot measure (e.g. PAPI is unavailable, ``__DAISY_PAPI_VERSION``
    is unset or a requested event does not exist). Never terminates the process.
    """
    reason = _instrumentation_not_ready_reason()
    if reason is not None:
        raise InstrumentationNotReady(reason)


def try_ensure_instrumentation_ready() -> bool:
    """Like :func:`ensure_instrumentation_ready`, but warns instead of raising.

    Returns ``True`` if the RTL was readied, ``False`` otherwise, and warns if
    instrumentation is configured but the RTL cannot measure. Initialization is only
    attempted when ``__DAISY_PAPI_VERSION`` is set and the RTL library can be
    located: the RTL reads its configuration once, so initializing it before the
    environment is configured would leave it unable to measure.
    """
    if not os.environ.get("__DAISY_PAPI_VERSION"):
        return False
    if _find_rtl_lib() is None:
        return False
    reason = _instrumentation_not_ready_reason()
    if reason is not None:
        warnings.warn(
            f"{reason}. Instrumented code will abort.", RuntimeWarning, stacklevel=2
        )
        return False
    return True


class CounterStatus(enum.IntEnum):
    """Mirror of ``__daisy_counter_status`` in ``daisy_rtl.h``."""

    AVAILABLE = 0
    UNAVAILABLE = 1
    #: PAPI initializes the component (e.g. cuda, rocm) when its events are first used.
    NOT_INITIALIZED = 2


_COUNTER_TARGETS = {"cpu": 0, "cuda": 1, "rocm": 2}


@dataclass(frozen=True)
class CounterTargetStatus:
    """Whether hardware counters of a target can be collected."""

    status: CounterStatus
    #: Explanation unless the counters are available.
    reason: Optional[str]


def counter_status(
    target: str, force_init: bool = False
) -> Optional[CounterTargetStatus]:
    """Whether hardware counters of ``target`` ("cpu", "cuda" or "rocm") can be collected.

    Reports whether PAPI's component for the target is enabled. Without
    ``force_init`` this takes microseconds, but GPU components PAPI initializes
    lazily are reported as :attr:`CounterStatus.NOT_INITIALIZED`. ``force_init``
    initializes them now, which takes a while (~0.4 s for cuda) and terminates the
    process if the GPU tooling aborts during initialization. Returns None if there
    is no shared RTL.
    """
    if target not in _COUNTER_TARGETS:
        raise ValueError(
            f"Unknown counter target {target!r}; expected one of {sorted(_COUNTER_TARGETS)}"
        )
    fn = _rtl_symbol(
        _RTL_COUNTER_STATUS_SYMBOL,
        ctypes.c_int,
        (ctypes.c_int, ctypes.c_bool, ctypes.POINTER(ctypes.c_char_p)),
    )
    if fn is None:
        return None
    reason = ctypes.c_char_p()
    status = fn(_COUNTER_TARGETS[target], force_init, ctypes.byref(reason))
    return CounterTargetStatus(
        status=CounterStatus(status),
        reason=(
            reason.value.decode(errors="replace") if reason.value is not None else None
        ),
    )


@dataclass(frozen=True)
class RtlTotalStats:
    """Aggregated runtime across all live regions in the shared RTL instance."""

    mean_us: float
    variance_us2: float
    #: Minimum invocation count over all regions (0 means some region is empty).
    count: int


def total_stats() -> Optional[RtlTotalStats]:
    """Live aggregate runtime stats from the shared RTL, or None.

    Returns None when the RTL is statically linked (no queryable shared instance)
    or when no region has recorded a run yet.
    """
    lib = _rtl_lib()
    if lib is None:
        return None
    try:
        fn = lib["__daisy_instrumentation_total_stats"]
    except (AttributeError, KeyError, ValueError):
        return None
    fn.restype = ctypes.c_bool
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_longlong),
    ]
    mean = ctypes.c_double(0.0)
    variance = ctypes.c_double(0.0)
    count = ctypes.c_longlong(0)
    if not fn(ctypes.byref(mean), ctypes.byref(variance), ctypes.byref(count)):
        return None
    return RtlTotalStats(
        mean_us=mean.value, variance_us2=variance.value, count=count.value
    )


class _DaisyMetadata(ctypes.Structure):
    """Mirror of ``__daisy_metadata_t`` in ``daisy_rtl.h`` (field order matters)."""

    _fields_ = [
        ("file_name", ctypes.c_char_p),
        ("function_name", ctypes.c_char_p),
        ("line_begin", ctypes.c_long),
        ("line_end", ctypes.c_long),
        ("column_begin", ctypes.c_long),
        ("column_end", ctypes.c_long),
        ("sdfg_name", ctypes.c_char_p),
        ("sdfg_file", ctypes.c_char_p),
        ("arg_capture_path", ctypes.c_char_p),
        ("features_file", ctypes.c_char_p),
        ("opt_report_file", ctypes.c_char_p),
        ("element_id", ctypes.c_size_t),
        ("element_type", ctypes.c_char_p),
        ("target_type", ctypes.c_char_p),
        ("loopnest_index", ctypes.c_int),
        ("num_loops", ctypes.c_size_t),
        ("num_maps", ctypes.c_size_t),
        ("num_fors", ctypes.c_size_t),
        ("num_whiles", ctypes.c_size_t),
        ("max_depth", ctypes.c_size_t),
        ("is_perfectly_nested", ctypes.c_bool),
        ("is_perfectly_parallel", ctypes.c_bool),
        ("is_elementwise", ctypes.c_bool),
        ("has_side_effects", ctypes.c_bool),
        ("region_uuid", ctypes.c_char_p),
        ("transfer_tuning_session_id", ctypes.c_char_p),
        ("source_loop_id", ctypes.c_longlong),
        ("member_loops_json", ctypes.c_char_p),
        ("expected_performance_json", ctypes.c_char_p),
        ("vector_distance", ctypes.c_double),
    ]


_EVENT_SET_CUDA = 1


class GpuRegion:
    """Time a block of host code that launches GPU work as an RTL region.

    Uses the same entry points as generated code (init/enter/exit/finalize with the
    CUDA/HIP event set), so a reference such as ``torch.mm`` is measured -- and its
    counters collected -- exactly like a compiled kernel::

        region = GpuRegion("baseline")
        with region:
            torch.mm(a, b, out=c)

    The RTL must be a shared library loaded into this process (the GPU runtime is
    resolved from the already-loaded one) and ready to measure, see
    :func:`ensure_instrumentation_ready`, which raises otherwise.
    """

    def __init__(self, name: str, target_type: str = "ROCM"):
        ensure_instrumentation_ready()
        lib = _rtl_lib()
        if lib is None:
            raise InstrumentationNotReady(
                "The daisy instrumentation library could not be loaded"
            )
        self._init = lib["__daisy_instrumentation_init"]
        self._init.restype = ctypes.c_size_t
        self._init.argtypes = [ctypes.POINTER(_DaisyMetadata), ctypes.c_int]
        self._calls = {}
        for sym in ("enter", "exit", "finalize"):
            fn = lib[f"__daisy_instrumentation_{sym}"]
            fn.restype = None
            fn.argtypes = [ctypes.c_size_t]
            self._calls[sym] = fn
        # Keep the encoded strings alive for as long as the RTL may read them.
        self._strings = [s.encode() for s in (name, target_type, "", "[]", "map")]
        uuid, target, empty, members, element = self._strings
        self._md = _DaisyMetadata(
            file_name=empty,
            function_name=uuid,
            sdfg_name=uuid,
            sdfg_file=empty,
            arg_capture_path=empty,
            features_file=empty,
            opt_report_file=empty,
            element_type=element,
            target_type=target,
            region_uuid=uuid,
            transfer_tuning_session_id=empty,
            member_loops_json=members,
            expected_performance_json=empty,
            vector_distance=-1.0,
        )
        self._id = None

    def __enter__(self) -> "GpuRegion":
        self._id = self._init(ctypes.byref(self._md), _EVENT_SET_CUDA)
        self._calls["enter"](self._id)
        return self

    def __exit__(self, *exc) -> None:
        self._calls["exit"](self._id)
        self._calls["finalize"](self._id)


def _find_schema() -> Path:
    """Locate the daisy-trace JSON schema.

    In an installed/built wheel the schema is shipped as package data next to this
    module (CMake installs ``rtl/schema/daisy_trace.schema.json`` into
    ``docc/benchmarks``). When running from a source checkout that install has not
    happened, so fall back to the canonical copy under ``rtl/schema``.
    """
    bundled = Path(__file__).with_name(_SCHEMA_FILENAME)
    if bundled.is_file():
        return bundled

    # rtl.py -> docc/python/docc/benchmarks/rtl.py ; schema -> docc/rtl/schema/...
    repo_schema = (
        Path(__file__).resolve().parents[3] / "rtl" / "schema" / _SCHEMA_FILENAME
    )
    if repo_schema.is_file():
        return repo_schema

    raise FileNotFoundError(
        f"Could not locate {_SCHEMA_FILENAME}; expected it next to {bundled} "
        f"(installed wheel) or at {repo_schema} (source checkout)."
    )


def load_schema() -> dict:
    """Return the bundled daisy-trace JSON schema as a dict."""
    with open(_find_schema(), "r") as f:
        return json.load(f)


class TraceValidationError(ValueError):
    """Raised when a trace does not conform to the daisy-trace schema."""

    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__("Trace failed schema validation:\n" + "\n".join(errors))


def validate(instance: Any, schema: Optional[dict] = None) -> List[str]:
    """Validate a parsed trace object against the schema.

    Returns a list of human-readable error strings (empty when valid). Requires
    the optional ``jsonschema`` dependency.
    """
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:  # pragma: no cover - exercised only without dep
        raise ImportError(
            "Validating daisy traces requires the 'jsonschema' package. "
            "Install it with `pip install jsonschema`."
        ) from exc

    if schema is None:
        schema = load_schema()

    validator = Draft202012Validator(schema)
    errors: List[str] = []
    for error in sorted(
        validator.iter_errors(instance), key=lambda e: list(e.absolute_path)
    ):
        location = "/".join(str(p) for p in error.absolute_path) or "<root>"
        errors.append(f"{location}: {error.message}")
    return errors


@dataclass(frozen=True)
class SourcePos:
    line: int
    col: int

    @classmethod
    def from_dict(cls, d: dict) -> "SourcePos":
        return cls(line=d["line"], col=d["col"])


@dataclass(frozen=True)
class SourceRange:
    file: str
    begin: SourcePos
    end: SourcePos

    @classmethod
    def from_dict(cls, d: dict) -> "SourceRange":
        return cls(
            file=d["file"],
            begin=SourcePos.from_dict(d["from"]),
            end=SourcePos.from_dict(d["to"]),
        )


@dataclass(frozen=True)
class LoopInfo:
    loopnest_index: int
    num_loops: int
    num_maps: int
    num_fors: int
    num_whiles: int
    max_depth: int
    is_perfectly_nested: bool
    is_perfectly_parallel: bool
    is_elementwise: bool
    has_side_effects: bool

    @classmethod
    def from_dict(cls, d: dict) -> "LoopInfo":
        return cls(
            loopnest_index=d["loopnest_index"],
            num_loops=d["num_loops"],
            num_maps=d["num_maps"],
            num_fors=d["num_fors"],
            num_whiles=d["num_whiles"],
            max_depth=d["max_depth"],
            is_perfectly_nested=d["is_perfectly_nested"],
            is_perfectly_parallel=d["is_perfectly_parallel"],
            is_elementwise=d["is_elementwise"],
            has_side_effects=d["has_side_effects"],
        )


@dataclass(frozen=True)
class MetricStat:
    """Aggregated statistics for a single counter (aggregated traces).

    ``mean``/``variance``/``min``/``max`` may be ``None`` for provided
    (``static:::``) metrics whose value was non-finite at capture time.
    """

    mean: Optional[float]
    variance: Optional[float]
    count: int
    min: Optional[float]
    max: Optional[float]

    @classmethod
    def from_dict(cls, d: dict) -> "MetricStat":
        return cls(
            mean=d["mean"],
            variance=d["variance"],
            count=d["count"],
            min=d["min"],
            max=d["max"],
        )


class TraceRegion:
    """A single region event, wrapping the raw trace dict with typed accessors."""

    def __init__(self, raw: dict):
        self._raw = raw

    # -- Raw / identity ----------------------------------------------------
    @property
    def raw(self) -> dict:
        return self._raw

    @property
    def category(self) -> str:
        return self._raw["cat"]

    @property
    def is_aggregated(self) -> bool:
        return self.category == AGGREGATED_CAT

    @property
    def name(self) -> str:
        return self._raw["name"]

    @property
    def pid(self) -> int:
        return self._raw["pid"]

    @property
    def tid(self) -> int:
        return self._raw["tid"]

    @property
    def ts_us(self) -> Optional[float]:
        return self._raw.get("ts")

    @property
    def dur_us(self) -> Optional[float]:
        return self._raw.get("dur")

    # -- Source metadata ---------------------------------------------------
    @property
    def _args(self) -> dict:
        return self._raw["args"]

    @property
    def function(self) -> str:
        return self._args["function"]

    @property
    def module(self) -> str:
        return self._args["module"]

    @property
    def target_type(self) -> str:
        return self._args.get("target_type", "")

    @cached_property
    def source_ranges(self) -> List[SourceRange]:
        return [SourceRange.from_dict(r) for r in self._args.get("source_ranges", [])]

    # -- docc metadata -----------------------------------------------------
    @property
    def _docc(self) -> dict:
        return self._args["docc"]

    @property
    def sdfg_name(self) -> str:
        return self._docc.get("sdfg_name", "")

    @property
    def sdfg_file(self) -> str:
        return self._docc.get("sdfg_file", "")

    @property
    def arg_capture_path(self) -> str:
        return self._docc.get("arg_capture_path", "")

    @property
    def features_file(self) -> str:
        return self._docc.get("features_file", "")

    @property
    def opt_report_file(self) -> str:
        return self._docc.get("opt_report_file", "")

    @property
    def has_element(self) -> bool:
        """True when SDFG element metadata (id/type/loop_info) is present."""
        return "element_id" in self._docc

    @property
    def element_id(self) -> Optional[int]:
        return self._docc.get("element_id")

    @property
    def source_loop_id(self) -> Optional[int]:
        """Source loop ID shared by tuned loop events from one cutout, if known."""
        return self._docc.get("source_loop_id")

    @property
    def member_loops(self) -> List[dict]:
        """Loop IDs and source ranges enclosed by a provenance-grouped span."""
        return list(self._docc.get("member_loops", []))

    @property
    def member_element_ids(self) -> List[int]:
        """SDFG element IDs for all loops enclosed by a provenance-grouped span."""
        return [member["element_id"] for member in self.member_loops]

    @property
    def expected_performance(self) -> Optional[Dict[str, Any]]:
        """Backend-predicted performance metrics; these are not measured results."""
        rpc_optimization = self._docc.get("rpc_optimization")
        return (
            rpc_optimization.get("expected_performance") if rpc_optimization else None
        )

    @property
    def vector_distance(self) -> Optional[float]:
        """Embedding distance to the transfer-tuning result, if recorded."""
        rpc_optimization = self._docc.get("rpc_optimization")
        return rpc_optimization.get("vector_distance") if rpc_optimization else None

    @property
    def element_type(self) -> Optional[str]:
        return self._docc.get("element_type")

    @property
    def loopnest_index(self) -> Optional[int]:
        return self._docc.get("loopnest_index")

    @cached_property
    def loop_info(self) -> Optional[LoopInfo]:
        li = self._docc.get("loop_info")
        return LoopInfo.from_dict(li) if li is not None else None

    # -- Metrics -----------------------------------------------------------
    @property
    def _metrics(self) -> dict:
        return self._args.get("metrics", {})

    @cached_property
    def counters(self) -> Dict[str, int]:
        """PAPI counter values for a per-invocation region (empty if aggregated)."""
        if self.is_aggregated:
            return {}
        return dict(self._metrics)

    @cached_property
    def counter_stats(self) -> Dict[str, MetricStat]:
        """Aggregated PAPI counter statistics (empty for per-invocation regions).

        Excludes the reserved ``runtime`` block and ``static:::`` provided metrics.
        """
        if not self.is_aggregated:
            return {}
        out: Dict[str, MetricStat] = {}
        for key, val in self._metrics.items():
            if key == _RUNTIME_KEY or key.startswith(STATIC_PREFIX):
                continue
            out[key] = MetricStat.from_dict(val)
        return out

    @cached_property
    def static_metrics(self) -> Dict[str, MetricStat]:
        """User-provided (``static:::``) metric statistics, keyed without the prefix."""
        if not self.is_aggregated:
            return {}
        out: Dict[str, MetricStat] = {}
        for key, val in self._metrics.items():
            if key.startswith(STATIC_PREFIX):
                out[key[len(STATIC_PREFIX) :]] = MetricStat.from_dict(val)
        return out

    @cached_property
    def runtime(self) -> Optional[MetricStat]:
        """Aggregated runtime statistics in microseconds (aggregated traces only)."""
        rt = self._metrics.get(_RUNTIME_KEY) if self.is_aggregated else None
        return MetricStat.from_dict(rt) if rt is not None else None

    @property
    def runtime_mean_us(self) -> Optional[float]:
        """Mean runtime in microseconds.

        For aggregated traces this is ``runtime.mean``; for per-invocation traces
        it is this event's own ``dur``.
        """
        if self.is_aggregated:
            return self.runtime.mean if self.runtime is not None else None
        return self.dur_us

    @property
    def runtime_min_us(self) -> Optional[float]:
        """Best (minimum) runtime in microseconds.

        The min over the aggregated samples is the steady-state estimate.
        """
        if self.is_aggregated:
            return self.runtime.min if self.runtime is not None else None
        return self.dur_us

    def metric(self, name: str) -> Optional[Union[int, float]]:
        """Return a representative value for ``name``.

        For per-invocation regions this is the raw counter value; for aggregated
        regions it is the counter/static metric mean. Returns ``None`` if absent.
        """
        if not self.is_aggregated:
            return self.counters.get(name)
        if name in self.counter_stats:
            return self.counter_stats[name].mean
        if name in self.static_metrics:
            return self.static_metrics[name].mean
        return None

    def __repr__(self) -> str:
        return (
            f"TraceRegion(name={self.name!r}, module={self.module!r}, "
            f"target={self.target_type!r}, aggregated={self.is_aggregated})"
        )


class Trace:
    """A parsed, validated daisy trace: a collection of :class:`TraceRegion`."""

    def __init__(self, raw: dict):
        self._raw = raw
        self._regions = [TraceRegion(e) for e in raw.get("traceEvents", [])]

    # -- Construction ------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict, validate_schema: bool = True) -> "Trace":
        """Build a :class:`Trace` from an already-parsed dict.

        Raises :class:`TraceValidationError` if ``validate_schema`` is set and the
        data does not conform to the schema.
        """
        if validate_schema:
            errors = validate(data)
            if errors:
                raise TraceValidationError(errors)
        return cls(data)

    @classmethod
    def load(cls, path: Union[str, Path], validate_schema: bool = True) -> "Trace":
        """Read a trace JSON file, optionally validate it, and return a :class:`Trace`."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data, validate_schema=validate_schema)

    def save(self, path: Union[str, Path], indent: Optional[int] = None) -> None:
        """Write this trace back to a JSON file (the daisy-trace format)."""
        with open(path, "w") as f:
            json.dump(self._raw, f, indent=indent)

    # -- Container protocol ------------------------------------------------
    @property
    def regions(self) -> List[TraceRegion]:
        return self._regions

    @property
    def raw(self) -> dict:
        return self._raw

    def __len__(self) -> int:
        return len(self._regions)

    def __iter__(self) -> Iterator[TraceRegion]:
        return iter(self._regions)

    def __getitem__(self, index: int) -> TraceRegion:
        return self._regions[index]

    @property
    def is_aggregated(self) -> bool:
        """True if the trace was captured in aggregate mode.

        Determined from the first region; a valid trace never mixes modes.
        """
        return bool(self._regions) and self._regions[0].is_aggregated

    # -- Queries -----------------------------------------------------------
    def filter(
        self,
        *,
        module: Optional[str] = None,
        function: Optional[str] = None,
        target_type: Optional[str] = None,
        element_type: Optional[str] = None,
        sdfg_name: Optional[str] = None,
    ) -> List[TraceRegion]:
        """Return regions matching all provided (non-``None``) criteria."""
        out = []
        for r in self._regions:
            if module is not None and r.module != module:
                continue
            if function is not None and r.function != function:
                continue
            if target_type is not None and r.target_type != target_type:
                continue
            if element_type is not None and r.element_type != element_type:
                continue
            if sdfg_name is not None and r.sdfg_name != sdfg_name:
                continue
            out.append(r)
        return out

    def by_element_id(self, element_id: int) -> List[TraceRegion]:
        """Return regions carrying the given SDFG ``element_id``."""
        return [r for r in self._regions if r.element_id == element_id]

    def hottest(self, n: Optional[int] = None) -> List[TraceRegion]:
        """Regions sorted by mean runtime (descending); ``n`` limits the count."""
        ranked = sorted(
            (r for r in self._regions if r.runtime_mean_us is not None),
            key=lambda r: cast(float, r.runtime_mean_us),
            reverse=True,
        )
        return ranked[:n] if n is not None else ranked

    def total_runtime_us(self) -> float:
        """Sum of mean runtimes across all regions (microseconds)."""
        return sum((r.runtime_mean_us or 0.0) for r in self._regions)

    # -- Combining ---------------------------------------------------------
    @staticmethod
    def _region_key(region: "TraceRegion") -> tuple:
        """Stable identity of a region across separate runs of the same workload.

        Matches on source/docc identity and excludes pid/tid/timestamps, which
        differ between runs.
        """
        return (
            region.name,
            region.function,
            region.module,
            region.sdfg_name,
            region.element_id,
        )

    @classmethod
    def combine(
        cls, traces: Sequence["Trace"], validate_schema: bool = False
    ) -> "Trace":
        """Combine multiple traces of the same workload into one.

        Intended for counter multiplexing: when the hardware can only measure a
        subset of counters at once, the workload is run once per counter group,
        producing several traces that each carry a slice of the ``metrics``. This
        takes the first trace as the reference for regions and timesteps (name,
        ts, dur, source/docc metadata, runtime) and unions the per-region
        ``metrics`` maps from the remaining traces into it.

        Regions are matched across traces by :meth:`_region_key` (source/docc
        identity, ignoring pid/tid/timestamps). On a metric-key collision the
        reference wins, so its ``runtime`` and any ``static:::`` values are kept.
        Returns a new :class:`Trace`; the inputs are not mutated.
        """
        traces = list(traces)
        if not traces:
            raise ValueError("Trace.combine() requires at least one trace")
        if len(traces) == 1:
            return cls.from_dict(
                copy.deepcopy(traces[0].raw), validate_schema=validate_schema
            )

        # Index each additional trace's per-region metrics by region key.
        extra_metrics: Dict[tuple, List[dict]] = {}
        for other in traces[1:]:
            for region in other.regions:
                metrics = region.raw.get("args", {}).get("metrics", {})
                extra_metrics.setdefault(cls._region_key(region), []).append(metrics)

        # Deep-copy the reference and union in the other traces' metrics.
        combined_raw = copy.deepcopy(traces[0].raw)
        for event in combined_raw.get("traceEvents", []):
            key = cls._region_key(TraceRegion(event))
            metrics = event.setdefault("args", {}).setdefault("metrics", {})
            for other_metrics in extra_metrics.get(key, []):
                for name, value in other_metrics.items():
                    metrics.setdefault(name, value)

        return cls.from_dict(combined_raw, validate_schema=validate_schema)
