"""A live demo: docc compiles a NumPy program for the Metis card, shows what it generated, and runs it on the card
against float64 and Axelera's hand-written op. Run ./watch_card.sh in a second terminal to see the card work.

    cd targets/axelera/benchmarks && python demo.py [rms_norm | layer_norm | linear] [--cores N]

Axelera's times are the recorded ones of results.json (python run.py measures them again).
"""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from harness import docc_module, release_card, roundings
from ops import _layer_norm, _linear, _rms_norm


def _norm_inputs(seed, rows=128, dim=1024, bias=False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, dim)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(dim)).astype(np.float32)
    b = (0.1 * rng.standard_normal(dim)).astype(np.float32)
    return (x, w, b) if bias else (x, w)


def rms_norm():
    x, w = _norm_inputs(0)
    x64 = x.astype(np.float64)
    return (x, w), x64 / np.sqrt((x64**2).mean(1, keepdims=True) + 1e-6) * w


def layer_norm():
    x, w, b = _norm_inputs(1, bias=True)
    x64 = x.astype(np.float64)
    centered = x64 - x64.mean(1, keepdims=True)
    return (x, w, b), centered / np.sqrt(x64.var(1, keepdims=True) + 1e-6) * w + b


def linear():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((128, 512)).astype(np.float32)
    w = (rng.standard_normal((512, 512)) / np.sqrt(512)).astype(np.float32)
    return (x, w), x.astype(np.float64) @ w.astype(np.float64)


CASES = {
    "rms_norm": ("RMSNorm, 128 × 1024", _rms_norm, rms_norm),
    "layer_norm": ("LayerNorm, 128 × 1024", _layer_norm, layer_norm),
    "linear": (
        "Linear x @ w, 128 × 512 × 512 (Ozaki, two int8 slices)",
        _linear,
        linear,
    ),
}


def step(text):
    print(f"\n\033[1m{text}\033[0m", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("case", nargs="?", default="rms_norm", choices=CASES)
    parser.add_argument("--cores", type=int, default=1)
    args = parser.parse_args()
    title, fn, make = CASES[args.case]
    inputs, expected = make()

    step("1. The card")
    print(
        subprocess.run(
            ["axdevice"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )

    step(f"2. docc compiles {fn.__name__} ({title}) for {args.cores} AI core(s)")
    start = time.perf_counter()
    module = docc_module(fn, *inputs, cores=args.cores)
    path = Path(module.path)
    print(f"   in {time.perf_counter() - start:.1f} s: {path}")
    source = path.read_text()
    print(
        f"   {source.count('with A.AICore(core=0)')} AI-core program(s), "
        f"{len(re.findall(r'with A.Datapath', source))} datapath(s), "
        f"{source.count('atomic.matmul')} matmul(s) on the MVM"
    )
    if module.traffic:
        t = module.traffic
        print(
            f"   moves {t.l1 / 1024:.0f} KiB between L1 and DDR/L2; the I/O lower bound is "
            f"{t.bound_l1 / 1024:.0f} KiB ({t.l1 / t.bound_l1:.2f}×)"
        )

    step("3. Runs on the card through docc's runtime, as a NumPy call")
    result = np.asarray(module.compiled(*inputs))
    release_card()
    print(
        f"   result {result.shape}, error {roundings(result, expected):.2f} float18 roundings vs. float64"
    )

    step("4. Runs on the card 100 times under the device's cycle profiler")
    values = dict(
        zip([n for n, role, _, _ in module.arguments if role == "in"], inputs)
    )
    timing = module.profile(**values)
    error = roundings(timing.outputs[0], expected)
    print(
        f"   docc:    {timing.us:7.1f} µs, error {error:.2f} float18 roundings vs. float64"
    )
    reference = _axelera_reference(args.case)
    if reference:
        print(
            f"   Axelera: {reference['us']:7.1f} µs, error {reference['roundings']:.2f}  "
            f"({reference['implementation'].removeprefix('axelera ')}, recorded)"
        )
        print(f"   docc / Axelera: {timing.us / reference['us']:.2f}×")


def _axelera_reference(case):
    results = Path(__file__).with_name("results.json")
    if not results.exists():
        return None
    rows = json.loads(results.read_text()).get(case, [])
    return next((r for r in rows if r["implementation"].startswith("axelera")), None)


if __name__ == "__main__":
    main()
