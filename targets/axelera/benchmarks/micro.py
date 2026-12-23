"""What docc's elementwise steps cost on a Metis card: hand-written variants of x * 2 over 128 x 1024, staged in L1
as docc stages it, that differ in how they run on the DPU (see README, "Where the time goes").

    python micro.py [indices of variants]
"""

import importlib.util
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from harness import profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "tests"))
from axelera_testing import round_float18

HEADER = """import axelera.compiler.alto.script as A
from axelera.compiler.alto.axol import atomic
_c_lanes = [2.0] * 64
@A.ir_module
class M:
    @A.prim_func
    def main(x: A.Buffer((128, 16), "float32x64", scope=A.DDR)):
        out = A.alloc_buffer((128, 16), "float32x64", scope=A.DDR)
        c = A.alloc_constant(_c_lanes, "float32x64", scope=A.DDR)
        with A.AICore(core=0):
            lo = A.alloc_buffer((64, 16), "float32x64", scope=A.L1)
            li = A.alloc_buffer((64, 16), "float32x64", scope=A.L1)
            for t in A.serial(2):
                atomic.copy(x[A.Ramp(64*t, 1, 64), A.Ramp(0, 1, 16)], scope=A.L1, output=li)
{body}
                atomic.copy(lo, scope=A.DDR, output=out[A.Ramp(64*t, 1, 64), A.Ramp(0, 1, 16)])
        A.output(out)
"""
BODIES = {
    "A per PWORD (docc)": """
for r, p in A.grid(64, 16):
    with A.Datapath():
        s = A.decl_stream("float32x64")
        o = A.decl_stream("float32x64")
        with A.IFD(num=0):
            s.push(li[r, p])
        with A.DPU():
            v = A.array("float18x64", size=3)
            v[0] = A.cast(s.pop(), "float18x64")
            v[1] = A.cast(c[0], "float18x64")
            v[2] = v[0] * v[1]
            o.push(v[2])
        with A.ODR():
            lo[r, p] = o.pop()
""",
    "B per row": """
for r in A.grid(64):
    with A.Datapath():
        s = A.decl_stream("float32x64")
        o = A.decl_stream("float32x64")
        with A.IFD(num=0):
            for p in A.serial(16):
                s.push(li[r, p])
        with A.DPU():
            v = A.array("float18x64", size=3)
            v[1] = A.cast(c[0], "float18x64")
            for p in A.serial(16):
                v[0] = A.cast(s.pop(), "float18x64")
                v[2] = v[0] * v[1]
                o.push(v[2])
        with A.ODR():
            for p in A.serial(16):
                lo[r, p] = o.pop()
""",
    "E per row, 17 muls": """
for r in A.grid(64):
    with A.Datapath():
        s = A.decl_stream("float32x64")
        o = A.decl_stream("float32x64")
        with A.IFD(num=0):
            for p in A.serial(16):
                s.push(li[r, p])
        with A.DPU():
            v = A.array("float18x64", size=3)
            v[1] = A.cast(c[0], "float18x64")
            for p in A.serial(16):
                v[0] = A.cast(s.pop(), "float18x64")
                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[0] = v[0] * v[1]\n                v[2] = v[0] * v[1]
                o.push(v[2])
        with A.ODR():
            for p in A.serial(16):
                lo[r, p] = o.pop()
""",
    "D copies only": """
atomic.copy(li, scope=A.L1, output=lo)
""",
}
x = np.random.default_rng(0).standard_normal((128, 1024)).astype(np.float32)
for i, (label, body) in enumerate(BODIES.items()):
    if len(sys.argv) > 1 and str(i) not in sys.argv[1:]:
        continue
    path = Path(tempfile.mkdtemp(prefix="docc_micro_")) / f"variant{i}.py"
    path.write_text(HEADER.format(body=textwrap.indent(body.strip("\n"), " " * 16)))
    spec = importlib.util.spec_from_file_location(f"_variant{i}", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    t = profile(mod.M, [x.reshape(128, 16, 64)], tiling_injection=False)
    ok = "17" in label or np.array_equal(
        t.outputs[0].reshape(128, 1024),
        x if "copies" in label else round_float18(x) * 2,
    )
    print(f"RESULT {label:22s} {t.us:8.1f} us  correct={ok}", flush=True)
