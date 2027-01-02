"""Builds generated AxScript modules for an Axelera device and runs them there through Axelera's runtime.

``build``, the axscript codegen's build step, compiles a module with alto for the device and renders it as a runtime
graph model (``model.json``), the format the Voyager SDK's own LLM path loads: the module's constant arguments
(``_docc_constant_arguments``, such as prepared weights) become constant tensors whose data the runtime uploads to DDR
once, when it loads the model, and the other arguments are the graph's inputs and outputs for every run.

``load``, the codegen's loader, returns a function that runs the module on a card of the generation it is compiled for
(the option ``axelera.arch`` or DOCC_AXELERA_ARCH, Metis by default): a worker process keeps the model loaded across
calls, so that constant arguments are uploaded once and again only when their arrays change; every call sends only the
other inputs.

State arguments (``_docc_state_updates``), such as a static KV cache that the module updates in place at a position,
are constant tensors too, which the module writes into: they stay on the device across calls. The module returns the
blocks it stores, which the host writes into the caller's array and into a copy of what the device holds; the host
uploads the argument again only when the caller's array differs from that copy, e.g. after it reset the cache.

The SDK runs in the interpreter DOCC_AXELERA_PYTHON names, by default this one. DOCC_AXELERA_DEVICE names the card
(an index or a name such as ``metis-0:1:0``); by default, the first of the module's generation.
"""

import ast
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.lib import format as npy

# The graph and kernel names of the rendered model. The renderer names the kernel's C entry point after them, so they
# must not be "main", which C reserves.
GRAPH = "docc_kernel"

# The runtime's name of the generation of a card (``DeviceInfo.hw_generation``), by alto's name of it, which modules
# declare (``_docc_generation``).
CARD_GENERATIONS = {"omega": "metis"}

_BUILD_SCRIPT = """
import importlib.util
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import axelera.aipu.atex as atex_base
from axelera.codegen.axmodel import AxModelConfig
from axelera.codegen.axmodel._engine import AxrModelEngine
from axelera.codegen.axmodel_graph._engine import render_graph_model
from axelera.compiler.alto.compiler.config import AltoConfig, HardwareGeneration, Target
from axelera.compiler.alto.compiler.driver import compile as alto_compile
from axelera.runtime import Context

module_path, name, output_dir, graph = sys.argv[1:5]
output_dir = Path(output_dir)
spec = importlib.util.spec_from_file_location("_docc_axscript", module_path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
# State arguments, which the module updates in place, persist on the device as constants do.
constant = set(getattr(module, "_docc_constant_arguments", [])) | set(getattr(module, "_docc_state_updates", {}))
generation = module._docc_generation

# One DDR pool per argument, so that the graph can declare each argument's role, and the ATEX the renderer reads, as
# the SDK compiles the kernels of its graph models.
compiled = output_dir / "alto"
alto_compile(
    getattr(module, name),
    AltoConfig(
        output_dir=compiled,
        generation=HardwareGeneration(generation),
        target=Target.DEVICE,
        num_cores=module._docc_num_cores,
        enable_tiling_injection=getattr(module, "_docc_tiling_injection", True),
        # docc plans tiles and places buffers itself: alto's tiling search and buffer promotion would redo both.
        enable_auto_tiling=False,
        enable_buffer_promotion=False,
        assign_unique_input_pools=True,
        # Without it, all outputs share one pool, which the renderer rejects for kernels with several outputs.
        assign_unique_output_pools=True,
        # Keeps the kernel's own constants in DDR, as the SDK's graph models do; the graph renderer rejects them in L2.
        enable_llm_support=True,
        emit_atex_artifacts=True,
        unpack_axm_archive=True,
        clean_output_dir=True,
    ),
)
(atex_path,) = sorted(compiled.rglob("model.atex"))

# The kernel's arguments in the order the runtime binds them; alto suffixes their names with an index.
atex = atex_base.from_file(str(atex_path))
atex.name = graph
axr = AxrModelEngine(AxModelConfig()).render(atex)
io = [(list(i.shape), i.dtype, re.sub(r"_\\d+$", "", i.name), "input") for i in axr.inputs]
io += [(list(o.shape), o.dtype, re.sub(r"_\\d+$", "", o.name), "output") for o in axr.outputs]
shared, tensors = {}, {}
for shape, dtype, argument, role in io:
    declaration = {"shape": shape, "dtype": dtype}
    if argument in constant:
        shared[argument] = {"type": "constant", **declaration, "binary_path": f"outlined_weights/{argument}.bin"}
    else:
        tensors[argument] = {"type": role, **declaration}
descriptor = {
    "name": name,
    "version": 1,
    "shared_tensors": shared,
    "graphs": {
        graph: {
            "tensors": tensors,
            "kernels": {
                graph: {
                    "path": f"compiled_artifacts/{graph}/model.atex",
                    "arguments": [
                        {"name": argument, "tensor": {"type": "input", "shape": shape, "dtype": dtype}}
                        for shape, dtype, argument, _ in io
                    ],
                }
            },
            "graph": [
                {"kernel": graph, "argument_values": [{"name": a, "tensor_name": a} for _, _, a, _ in io]}
            ],
        }
    },
}

# The renderer reads one input directory; the constants' data is written by the caller before loading.
model_dir = output_dir / "model"
shutil.rmtree(model_dir, ignore_errors=True)
source = output_dir / "_graph_input"
shutil.rmtree(source, ignore_errors=True)
(source / "metadata_params").mkdir(parents=True)
(source / "outlined_weights").mkdir()
(source / "compiled_artifacts" / graph).mkdir(parents=True)
shutil.copyfile(atex_path, source / "compiled_artifacts" / graph / "model.atex")
(source / "metadata_params" / "runtime_metadata.json").write_text(json.dumps(descriptor, indent=2))
for argument, declaration in shared.items():
    np.zeros(declaration["shape"], declaration["dtype"]).tofile(source / declaration["binary_path"])
rendered = output_dir / "_render"
shutil.rmtree(rendered, ignore_errors=True)
rendered.mkdir()
render_graph_model(model_name=name, generation=generation, input_paths=[source], output_path=rendered)
with zipfile.ZipFile(rendered / f"{name}.axm") as archive:
    archive.extractall(model_dir)
shutil.rmtree(source)
shutil.rmtree(rendered)

# The runtime parses the model without a device, which checks it is one it can load.
Context().load_model(str(model_dir / "model.json"))
"""

_WORKER_SCRIPT = """
import io
import json
import sys
import time

import numpy as np
from numpy.lib import format as npy
from axelera.runtime import Context

model_json, wanted, cores, graph_name, generation = sys.argv[1:6]
cores = int(cores)
requests, replies = sys.stdin.buffer, sys.stdout.buffer


def reply(message):
    replies.write((json.dumps(message) + "\\n").encode())
    replies.flush()


def receive():
    # Length-prefixed .npy blocks: numpy reads arrays only from seekable files, which a pipe is not.
    size = int.from_bytes(requests.read(8), "little")
    return npy.read_array(io.BytesIO(requests.read(size)))


def send(array):
    block = io.BytesIO()
    npy.write_array(block, array)
    replies.write(len(block.getvalue()).to_bytes(8, "little") + block.getvalue())


def card(context):
    # The card named by index or name, else the first of the module's generation.
    cards = context.list_devices()
    found = ", ".join(f"{d.name} ({d.hw_generation.name})" for d in cards) or "none"
    if wanted:
        named = [d for i, d in enumerate(cards) if wanted in (str(i), d.name)]
        if not named:
            raise RuntimeError(f"no Axelera card {wanted} (DOCC_AXELERA_DEVICE); cards: {found}")
        if named[0].hw_generation.name != generation:
            raise RuntimeError(f"card {named[0].name} is not a {generation} card, which the module is compiled for")
        return named[0]
    for d in cards:
        if d.hw_generation.name == generation:
            return d
    raise RuntimeError(
        f"no Axelera {generation} card, which the module is compiled for (axelera.arch); cards: {found}"
    )


try:
    context = Context()
    connection = context.device_connect(device=card(context), num_sub_devices=cores)
    model = context.load_model(model_json)
    instance = connection.load_model_instance(model)
    graph = json.loads(model.graphs)[graph_name]
    reply({"ready": True})
except Exception as error:
    reply({"error": f"{type(error).__name__}: {error}"})
    sys.exit(1)

for line in requests:
    request = json.loads(line)
    try:
        if request["op"] == "reload":
            # The constants' blobs changed: loading the model and its instance again uploads them.
            model = context.load_model(model_json)
            instance = connection.load_model_instance(model)
            reply({"ok": True})
            continue
        inputs = [receive() for _ in graph["inputs"]]
        outputs = [np.zeros(o["shape"], o["dtype"]) for o in graph["outputs"]]
        start = time.perf_counter()
        instance._run_graph(graph=graph_name, inputs=inputs, outputs=outputs)
        reply({"ok": True, "seconds": time.perf_counter() - start})
        for output in outputs:
            send(output)
        replies.flush()
    except Exception as error:
        reply({"error": f"{type(error).__name__}: {error}"})
"""


def send(stream, array: np.ndarray) -> None:
    """Writes ``array`` to ``stream`` as a length-prefixed .npy block: numpy reads arrays only from seekable files,
    which the worker's pipes are not."""
    block = io.BytesIO()
    npy.write_array(block, array)
    stream.write(len(block.getvalue()).to_bytes(8, "little") + block.getvalue())


def receive(stream) -> np.ndarray:
    """Reads an array ``send`` wrote."""
    size = int.from_bytes(stream.read(8), "little")
    return npy.read_array(io.BytesIO(stream.read(size)))


# What the AI cores' RISC-V report in a module's status output when they cannot do what the program says; they then
# do something safe instead, and the host raises before any output reaches the caller.
STATUS = "_docc_status"
# The prefix of the outputs returning the blocks the module stores into a state argument, named after it.
STATE_ROWS = "_docc_state_rows_"
STATUS_REASONS = {
    1: "a scalar was loaded from outside its array",
    2: "a block was copied from outside its array",
    3: "a loop whose trip count the program computes would not iterate, which the device does not support",
    4: "the RISC-V could not find the tasks of a loop's body to replay",
    5: "a replayed task of a loop's body failed",
}
# Statuses from 4 on are failures of the device, not of the data the program selected.
DEVICE_FAILURE = 4


def check_status(value: float) -> None:
    """Raises if a module's status output reports an error."""
    if value != 0:
        reason = STATUS_REASONS.get(int(value), f"status {value}")
        if value >= DEVICE_FAILURE:
            raise RuntimeError(f"Axelera device: {reason}")
        raise IndexError(f"the program selected data the device cannot read: {reason}")


# Floats narrower than float32, of NumPy and ml_dtypes, by their dtype names.
_NARROW_FLOATS = {"float16", "bfloat16", "float8_e4m3fn", "float8_e5m2"}


def to_pwords(arg, count: int, shape, lanes: int = 64, packing=None, tiles=None):
    """The first ``count`` elements of ``arg`` as the module's DDR buffer of PWORDs: ``shape`` + (``lanes``,),
    zero-padded for arrays, broadcast across all lanes for scalar inputs. ``tiles``, (rows, PWORDs per row) of a matrix
    and of its tiles, stores the matrix tile after tile, the tiles along its rows next to each other.
    """
    if packing is not None:
        logical, physical = packing
        logical_shapes = (tuple(logical), (int(np.prod(logical)),))
        if tuple(arg.shape) not in logical_shapes or int(np.prod(physical)) != count:
            raise ValueError(
                f"input shape {arg.shape} does not match packing {packing} with {count} elements"
            )
        packed = np.zeros(physical, dtype=arg.dtype)
        packed[: logical[0], : logical[1]] = arg.reshape(logical)
        arg = packed
    if np.isscalar(arg):
        return np.full((*shape, lanes), arg, dtype=np.float32)
    # The cores store no float narrower than float32: such arguments, as bfloat16 or FP8, reach them widened.
    if arg.dtype.name in _NARROW_FLOATS:
        arg = arg.astype(np.float32)
    if arg.dtype == np.int64:
        # Index arrays reach the device as 32-bit integers, which the RISC-V computes offsets and trip counts with as
        # floats.
        if arg.size and (arg.min() < -(2**24) or arg.max() > 2**24):
            raise ValueError(
                "an int64 argument holds values beyond 2**24, which the device does not read exactly"
            )
        arg = arg.astype(np.int32)
    padded = np.zeros(int(np.prod(shape)) * lanes, arg.dtype)
    padded[:count] = arg.reshape(-1)[:count]
    if tiles is not None:
        rows, pwords, tile_rows, tile_pwords = tiles
        padded = (
            padded.reshape(
                rows // tile_rows, tile_rows, pwords // tile_pwords, tile_pwords, lanes
            )
            .transpose(0, 2, 1, 3, 4)
            .copy()
        )
    return padded.reshape(*shape, lanes)


def _sdk_python() -> str:
    """The interpreter with the Voyager SDK (axelera-compiler and axelera-runtime): DOCC_AXELERA_PYTHON, else this
    one, as when docc is installed into the SDK's environment."""
    return os.environ.get("DOCC_AXELERA_PYTHON") or sys.executable


def _sdk_env(python: str) -> dict:
    # The SDK's helper executables (e.g. axkernelcc) are installed next to its interpreter.
    return dict(
        os.environ,
        PATH=os.path.dirname(python) + os.pathsep + os.environ.get("PATH", ""),
    )


_CARDS_SCRIPT = """
import json
from axelera.runtime import Context
print(json.dumps([[d.name, d.hw_generation.name] for d in Context().list_devices()]))
"""


def cards() -> list[tuple[str, str]]:
    """The Axelera cards attached, as (name, generation), e.g. ("metis-0:1:0", "metis"), as the runtime lists them."""
    python = _sdk_python()
    result = subprocess.run(
        [python, "-c", _CARDS_SCRIPT],
        capture_output=True,
        text=True,
        env=_sdk_env(python),
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"the Axelera runtime cannot list the cards:\n{result.stderr[-2000:]}"
        )
    return [tuple(card) for card in json.loads(result.stdout.strip().splitlines()[-1])]


def _module_globals(module_path: str) -> dict:
    found = {}
    with open(module_path) as module:
        for line in module:
            for key in (
                "_docc_arguments",
                "_docc_row_result_outputs",
                "_docc_row_result_inputs",
                "_docc_argument_order",
                "_docc_argument_sources",
                "_docc_input_packing",
                "_docc_tile_layouts",
                "_docc_constant_arguments",
                "_docc_state_updates",
                "_docc_num_cores",
                "_docc_generation",
                "_docc_trip_counts",
            ):
                if line.startswith(f"{key} = "):
                    found[key] = ast.literal_eval(line.split("=", 1)[1].strip())
    return found


def build(module_path: str, name: str) -> Path:
    """Compiles the ir_module ``name`` of ``module_path`` for the device and renders it as a runtime graph model, with
    the module's constant arguments as constant tensors; returns the directory holding its ``model.json``. A model
    rendered after the module was last written is reused. The constants' blobs are zeros until ``load``'s runner
    writes the arguments' data."""
    output_dir = Path(module_path).parent / "device"
    model_json = output_dir / "model" / "model.json"
    if (
        model_json.exists()
        and model_json.stat().st_mtime >= os.stat(module_path).st_mtime
    ):
        return model_json.parent
    python = _sdk_python()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [python, "-c", _BUILD_SCRIPT, module_path, name, str(output_dir), GRAPH],
        capture_output=True,
        text=True,
        env=_sdk_env(python),
        check=False,
    )
    # alto's warnings, such as DMAs split into many transfers, which can lose the device at run time.
    (output_dir / "build.log").write_text(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            f"building the device model of {module_path} failed:\n{result.stderr[-4000:]}"
        )
    return output_dir / "model"


def _blob_paths(model_dir: Path) -> dict[str, Path]:
    """The blob file each constant tensor of the rendered model is loaded from, by tensor name."""
    spec = json.loads((model_dir / "model.json").read_text())
    return {
        pool["name"]: model_dir / pool["blob_file"]
        for pool in spec["memory_pools"]
        if "blob_file" in pool
    }


class _Worker:
    """The SDK-side process holding the loaded model and a connection to the card's cores. At most one is alive per
    process: each holds cores the next one's connection would need, so starting one closes the one before.
    """

    _alive: "_Worker | None" = None

    def __init__(self, model_dir: Path, cores: int, generation: str) -> None:
        if _Worker._alive is not None:
            _Worker._alive.close()
        python = _sdk_python()
        self.process = subprocess.Popen(
            [
                python,
                "-c",
                _WORKER_SCRIPT,
                str(model_dir / "model.json"),
                os.environ.get("DOCC_AXELERA_DEVICE", ""),
                str(cores),
                GRAPH,
                CARD_GENERATIONS.get(generation, generation),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=_sdk_env(python),
        )
        _Worker._alive = self
        try:
            self._expect()
        except Exception:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        return self.process.poll() is not None or self.process.stdin.closed

    def _expect(self) -> dict:
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the Axelera runtime worker exited")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(f"Axelera runtime: {message['error']}")
        return message

    def reload(self) -> None:
        self.process.stdin.write(b'{"op": "reload"}\n')
        self.process.stdin.flush()
        self._expect()

    def run(self, inputs: list[np.ndarray], outputs: int) -> list[np.ndarray]:
        self.process.stdin.write(b'{"op": "run"}\n')
        for array in inputs:
            send(self.process.stdin, np.ascontiguousarray(array))
        self.process.stdin.flush()
        # The runtime's own time for the run, without the transfers through the pipes.
        self.last_run_seconds = self._expect().get("seconds")
        return [receive(self.process.stdout) for _ in range(outputs)]

    def close(self) -> None:
        """Ends the worker, which releases its connection to the card."""
        if _Worker._alive is self:
            _Worker._alive = None
        if self.process.poll() is None:
            if not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __del__(self) -> None:
        if getattr(self, "process", None) is not None:
            self.close()


def load(path: str, name: str, lanes: int = 64):
    """The module at ``path`` as a function taking the SDFG's arguments as flat NumPy arrays or float scalars,
    run on a card of the generation it is compiled for; see the module docstring."""
    found = _module_globals(path)
    generation = found["_docc_generation"]
    arguments = found["_docc_arguments"]
    constant = set(found.get("_docc_constant_arguments", []))
    state = found.get("_docc_state_updates", {})
    model_dir = build(path, name)
    spec = json.loads((model_dir / "model.json").read_text())["graphs"][GRAPH]
    blobs = _blob_paths(model_dir)
    order = found.get("_docc_argument_order", [argument for argument, *_ in arguments])
    sources = found.get("_docc_argument_sources", {})
    packing = found.get("_docc_input_packing", {})
    tile_layouts = found.get("_docc_tile_layouts", {})
    row_results = set(found.get("_docc_row_result_outputs", []))
    # Inputs a reduction reads a PWORD per element of, as the old values of an output it adds to: the host repeats
    # each element in every lane.
    row_inputs = set(found.get("_docc_row_result_inputs", []))
    public_position = {argument: i for i, argument in enumerate(order)}
    position = {
        argument: public_position[sources.get(argument, argument)]
        for argument, *_ in arguments
    }
    layouts = {argument: declaration for argument, *declaration in arguments}
    worker = None
    # The arrays the constants' blobs hold, by argument position: each position keeps the array it was uploaded from,
    # which also keeps that array's memory from being reused by another one while it is held.
    uploaded = {}
    # Per state argument, a copy of what the device holds.
    mirrors = {}

    def spread(argument, values):
        if argument not in row_inputs:
            return values
        _, count, _ = layouts[argument]
        return np.repeat(np.asarray(values).reshape(-1)[: count // lanes], lanes)

    def upload_state(argument, values):
        _, count, shape = layouts[argument]
        to_pwords(spread(argument, values), count, shape, lanes).tofile(blobs[argument])

    def run(*args):
        nonlocal worker
        # A sequential loop's body runs at least once on the device, and its count reaches it as a float.
        for argument, scale, offset, *divisor in found.get("_docc_trip_counts", []):
            value = args[public_position[argument]]
            trips = (offset + scale * value) // (divisor[0] if divisor else 1)
            if not 0 <= value < 2**24 or trips < 1:
                raise ValueError(
                    f"{argument}={value} gives {trips} iterations of a loop that the device "
                    "runs from 1 up to 2**24 times"
                )
        changed = False
        for argument in constant:
            i = position[argument]
            _, count, shape = layouts[argument]
            source = (
                args[i].__array_interface__["data"][0],
                args[i].shape,
                args[i].dtype,
            )
            if uploaded.get(i, (None,))[0] != source:
                to_pwords(
                    spread(argument, args[i]),
                    count,
                    shape,
                    lanes,
                    packing.get(order[i]),
                    tile_layouts.get(argument),
                ).tofile(blobs[argument])
                uploaded[i] = (source, args[i])
                run.constant_uploads += 1
                changed = True
        stale = [
            argument
            for argument in state
            if argument not in mirrors
            or mirrors[argument].shape != args[position[argument]].shape
            or not np.array_equal(mirrors[argument], args[position[argument]])
        ]
        if stale or (changed and state):
            # Loading the model again resets every state argument to its blob: each blob holds what the device should.
            for argument in state:
                if argument in stale:
                    mirrors[argument] = np.array(args[position[argument]], copy=True)
                upload_state(argument, mirrors[argument])
            run.state_uploads += len(stale)
            changed = True
        if worker is None or worker.closed:
            # A new worker loads the model with the constants' blobs as they are now.
            worker = _Worker(model_dir, found["_docc_num_cores"], generation)
        elif changed:
            worker.reload()
        inputs = []
        for tensor in spec["inputs"]:
            i = position[tensor["name"]]
            _, count, shape = layouts[tensor["name"]]
            inputs.append(
                to_pwords(
                    spread(tensor["name"], args[i]),
                    count,
                    shape,
                    lanes,
                    packing.get(order[i]),
                )
            )
        results = worker.run(inputs, len(spec["outputs"]))
        for tensor, result in zip(spec["outputs"], results):
            if tensor["name"] == STATUS:
                check_status(float(result.reshape(-1)[0]))
        rows = {}
        for tensor, result in zip(spec["outputs"], results):
            if tensor["name"] == STATUS:
                continue
            if tensor["name"].startswith(STATE_ROWS):
                rows[tensor["name"][len(STATE_ROWS) :]] = result.reshape(-1)
                continue
            i = position[tensor["name"]]
            _, count, _ = layouts[tensor["name"]]
            values = result.reshape(-1)
            if tensor["name"] in row_results:
                # A PWORD per element, which holds it in every lane.
                count //= lanes
                values = values.reshape(-1, lanes)[:, 0]
            # Into the caller's type, which may be narrower than the device's float32.
            np.copyto(args[i].reshape(-1)[:count], values[:count], casting="unsafe")
        # The blocks the module stored into state arguments, at the offsets the selecting inputs give.
        for argument, updates in state.items():
            targets = (
                args[position[argument]].reshape(-1),
                mirrors[argument].reshape(-1),
            )
            for row, elements, constant_offset, scale, selector, index in updates:
                offset = constant_offset + scale * int(
                    args[position[selector]].reshape(-1)[index]
                )
                for target in targets:
                    np.copyto(
                        target[offset : offset + elements],
                        rows[argument][row : row + elements],
                    )

    run.constant_uploads = 0
    run.state_uploads = 0
    return run
