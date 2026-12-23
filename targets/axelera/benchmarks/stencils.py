"""Manual, single-core AxScript five-point stencils; no docc lowering or time loop."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from harness import FLOAT18_EPS, PWORD, profile, sdk_root


def reference(x, columns):
    x = x.astype(np.float64)
    return 0.2 * (
        x[1:-1, 63 : 63 + columns]
        + x[1:-1, 64 : 64 + columns]
        + x[1:-1, 65 : 65 + columns]
        + x[:-2, 64 : 64 + columns]
        + x[2:, 64 : 64 + columns]
    )


def error_bound(x, columns):
    magnitude = reference(np.abs(x), columns)
    gamma = 8 * FLOAT18_EPS / (1 - 8 * FLOAT18_EPS)
    # Two-slice conversion resolves 1/8192; the final rounding loses at most half a step per tap.
    return gamma * magnitude + (1 + gamma) / 16384


def convolution_weights():
    weights = np.zeros((1, 3, 3, 64, 64), np.int8)
    lanes = np.arange(64)
    weights[0, 0, 1, lanes, lanes] = 1
    weights[0, 1, 1, lanes, lanes] = 1
    weights[0, 2, 1, lanes, lanes] = 1
    weights[0, 1, 1, lanes[:-1], lanes[1:]] = 1
    weights[0, 1, 1, lanes[1:], lanes[:-1]] = 1
    weights[0, 1, 0, 63, 0] = 1
    weights[0, 1, 2, 0, 63] = 1
    return weights


def mvm_weights(tile_blocks):
    span = (tile_blocks + 2) * PWORD
    weights = np.zeros((3 * span, tile_blocks * PWORD), np.int8)
    columns = np.arange(tile_blocks * PWORD)
    weights[columns + 64, columns] = 1
    weights[span + columns + 63, columns] = 1
    weights[span + columns + 64, columns] = 1
    weights[span + columns + 65, columns] = 1
    weights[2 * span + columns + 64, columns] = 1
    return weights


def make_module(variant, rows, blocks, tile_blocks, height=64):
    sdk_root()
    import axelera.compiler.alto.script as A
    from axelera.compiler.alto.axol import atomic, core

    scale = np.full((1, 64), 0.2, np.float32)
    if variant == "direct_shift":

        @A.ir_module
        class Direct:
            @A.prim_func
            def main(x: A.Buffer((rows + 2, blocks + 2), "float32x64", scope=A.DDR)):
                out = A.alloc_buffer((rows, blocks), "float32x64", scope=A.DDR)
                with A.AICore(core=0):
                    local = atomic.copy(x, scope=A.L1)
                    scalars = A.alloc_buffer(
                        (rows + 2, (blocks + 2) * 64),
                        "float32",
                        scope=A.L1,
                        data=local.data,
                    )
                    result = A.alloc_buffer((rows, blocks), "float32x64", scope=A.L1)
                    coefficient = A.alloc_constant(scale, "float32x64")
                    for r, p in A.grid(rows, blocks):
                        with A.Datapath():
                            s = A.decl_stream("float32x64")
                            vertical = A.decl_stream("float32x64")
                            o = A.decl_stream("float32x64")
                            with A.IFD(num=0):
                                for offset in A.serial(3):
                                    s.push(
                                        A.BufferLoad(
                                            scalars,
                                            (
                                                r + 1,
                                                A.Ramp(64 * p + 63 + offset, 1, 64),
                                            ),
                                        )
                                    )
                            with A.IFD(num=1):
                                for tap in A.serial(2):
                                    vertical.push(local[r + 2 * tap, p + 1])
                            with A.DPU():
                                v = A.array("float18x64", size=2)
                                v[0] = A.cast(s.pop(), "float18x64")
                                for tap in A.serial(2):
                                    v[0] = v[0] + A.cast(s.pop(), "float18x64")
                                for tap in A.serial(2):
                                    v[0] = v[0] + A.cast(vertical.pop(), "float18x64")
                                v[1] = A.cast(coefficient[0], "float18x64")
                                o.push(v[0] * v[1])
                            with A.ODR():
                                result[r, p] = o.pop()
                    atomic.copy(result, output=out)
                A.output(out)

        return Direct

    if variant in ("halo_transpose", "shift_swizzle"):
        selection = np.zeros((128, 192), np.int8)
        selection[np.arange(64), np.arange(63, 127)] = 1
        selection[np.arange(64, 128), np.arange(65, 129)] = 1
        use_transpose = variant == "halo_transpose"

        @A.ir_module
        class Tiled:
            @A.prim_func
            def main(x: A.Buffer((rows + 2, blocks + 2), "float32x64", scope=A.DDR)):
                out = A.alloc_buffer((rows, blocks), "float32x64", scope=A.DDR)
                windows_ddr = A.alloc_buffer(
                    (height, tile_blocks, 3), "float32x64", scope=A.DDR
                )
                neighbors_ddr = A.alloc_buffer(
                    (height, tile_blocks, 2), "float32x64", scope=A.DDR
                )
                with A.AICore(core=0):
                    local = A.alloc_buffer(
                        (height + 2, tile_blocks + 2), "float32x64", scope=A.L1
                    )
                    result = A.alloc_buffer(
                        (height, tile_blocks), "float32x64", scope=A.L1
                    )
                    neighbors_transpose = A.alloc_buffer(
                        (height, tile_blocks), "float32x64", scope=A.L1
                    )
                    neighbors_swizzle = A.alloc_buffer(
                        (height, tile_blocks, 2), "float32x64", scope=A.L1
                    )
                    coefficient = A.alloc_constant(scale, "float32x64")
                    for ty, tx in A.grid(rows // height, blocks // tile_blocks):
                        atomic.copy(
                            x[
                                A.Ramp(height * ty, 1, height + 2),
                                A.Ramp(tile_blocks * tx, 1, tile_blocks + 2),
                            ],
                            output=local,
                        )
                        if use_transpose:
                            transposed = atomic.vector_transpose(
                                local[
                                    A.Ramp(1, 1, height), A.Ramp(0, 1, tile_blocks + 2)
                                ],
                                dim0=0,
                                dim1=1,
                            )
                            horizontal = A.alloc_buffer(
                                (tile_blocks * 64, height // 64),
                                "float32x64",
                                scope=A.L1,
                            )
                            for column, row_block in A.grid(
                                tile_blocks * 64, height // 64
                            ):
                                with A.Datapath():
                                    s = A.decl_stream("float32x64")
                                    o = A.decl_stream("float32x64")
                                    with A.IFD(num=0):
                                        for tap in A.serial(3):
                                            s.push(
                                                transposed[column + 63 + tap, row_block]
                                            )
                                    with A.DPU():
                                        v = A.array("float18x64", size=1)
                                        v[0] = A.cast(s.pop(), "float18x64")
                                        v[0] = v[0] + A.cast(s.pop(), "float18x64")
                                        v[0] = v[0] + A.cast(s.pop(), "float18x64")
                                        o.push(v[0])
                                    with A.ODR():
                                        horizontal[column, row_block] = o.pop()
                            atomic.vector_transpose(
                                horizontal, dim0=0, dim1=1, output=neighbors_transpose
                            )
                        else:
                            for p in A.serial(tile_blocks):
                                atomic.copy(
                                    local[A.Ramp(1, 1, height), A.Ramp(p, 1, 3)],
                                    output=windows_ddr[
                                        A.Ramp(0, 1, height), p, A.Ramp(0, 1, 3)
                                    ],
                                )
                            _shifted = core.swizzle(
                                windows_ddr, selection, output=neighbors_ddr
                            )
                            atomic.copy(neighbors_ddr, output=neighbors_swizzle)
                        for r, p in A.grid(height, tile_blocks):
                            with A.Datapath():
                                s = A.decl_stream("float32x64")
                                vertical = A.decl_stream("float32x64")
                                o = A.decl_stream("float32x64")
                                with A.IFD(num=0):
                                    if use_transpose:
                                        s.push(neighbors_transpose[r, p])
                                    else:
                                        for tap in A.serial(2):
                                            s.push(neighbors_swizzle[r, p, tap])
                                with A.IFD(num=1):
                                    for tap in A.serial(2 if use_transpose else 3):
                                        vertical.push(
                                            local[
                                                r + (2 * tap if use_transpose else tap),
                                                p + 1,
                                            ]
                                        )
                                with A.DPU():
                                    v = A.array("float18x64", size=2)
                                    v[0] = A.cast(s.pop(), "float18x64")
                                    if not use_transpose:
                                        v[0] = v[0] + A.cast(s.pop(), "float18x64")
                                    for tap in A.serial(2 if use_transpose else 3):
                                        v[0] = v[0] + A.cast(
                                            vertical.pop(), "float18x64"
                                        )
                                    v[1] = A.cast(coefficient[0], "float18x64")
                                    o.push(v[0] * v[1])
                                with A.ODR():
                                    result[r, p] = o.pop()
                        atomic.copy(
                            result,
                            output=out[
                                A.Ramp(height * ty, 1, height),
                                A.Ramp(tile_blocks * tx, 1, tile_blocks),
                            ],
                        )
                A.output(out)

        return Tiled

    if variant not in ("convolution", "mvm"):
        raise ValueError(f"unknown stencil variant: {variant}")
    weights = convolution_weights()
    matrix_weights = np.ascontiguousarray(
        mvm_weights(tile_blocks)
        .reshape(3 * (tile_blocks + 2) * PWORD, tile_blocks, PWORD)
        .transpose(1, 0, 2)
    )
    use_mvm = variant == "mvm"
    quant_scale = np.array([[64.0] * 64, [128.0] * 64], np.float32)
    reconstruction = np.array([[0.2 / 64] * 64, [0.2 / 8192] * 64], np.float32)

    @A.ir_module
    class Convolution:
        @A.prim_func
        def main(x: A.Buffer((rows + 2, blocks + 2), "float32x64", scope=A.DDR)):
            qhi = A.alloc_buffer((rows + 2, blocks + 2), "int8x64", scope=A.DDR)
            qlo = A.alloc_buffer((rows + 2, blocks + 2), "int8x64", scope=A.DDR)
            high = A.alloc_buffer((rows, blocks), "float32x64", scope=A.DDR)
            low = A.alloc_buffer((rows, blocks), "float32x64", scope=A.DDR)
            out = A.alloc_buffer((rows, blocks), "float32x64", scope=A.DDR)
            with A.AICore(core=0):
                local = A.alloc_buffer((rows + 2, blocks + 2), "float32x64", scope=A.L1)
                hi = A.alloc_buffer((rows + 2, blocks + 2), "int8x64", scope=A.L1)
                lo = A.alloc_buffer((rows + 2, blocks + 2), "int8x64", scope=A.L1)
                qscale = A.alloc_constant(quant_scale, "float32x64")
                atomic.copy(x, output=local)
                for r in A.grid(rows + 2):
                    with A.Datapath():
                        s = A.decl_stream("float32x64")
                        oh = A.decl_stream("int8x64")
                        with A.IFD(num=0):
                            for p in A.serial(blocks + 2):
                                s.push(local[r, p])
                        with A.DPU():
                            v = A.array("float18x64", size=2)
                            for p in A.serial(blocks + 2):
                                v[0] = A.cast(s.pop(), "float18x64")
                                v[1] = v[0] * A.cast(qscale[0], "float18x64")
                                oh.push(A.cast(v[1], "int8x64"))
                        with A.ODR():
                            for p in A.serial(blocks + 2):
                                hi[r, p] = oh.pop()
                for r in A.grid(rows + 2):
                    with A.Datapath():
                        s = A.decl_stream("float32x64")
                        sh = A.decl_stream("int8x64")
                        ol = A.decl_stream("int8x64")
                        with A.IFD(num=0):
                            for p in A.serial(blocks + 2):
                                s.push(local[r, p])
                        with A.IFD(num=1):
                            for p in A.serial(blocks + 2):
                                sh.push(hi[r, p])
                        with A.DPU():
                            v = A.array("float18x64", size=3)
                            for p in A.serial(blocks + 2):
                                v[0] = A.cast(s.pop(), "float18x64")
                                v[0] = v[0] * A.cast(qscale[0], "float18x64")
                                v[1] = A.cast(sh.pop(), "float18x64")
                                v[2] = v[0] - v[1]
                                v[2] = v[2] * A.cast(qscale[1], "float18x64")
                                ol.push(A.cast(v[2], "int8x64"))
                        with A.ODR():
                            for p in A.serial(blocks + 2):
                                lo[r, p] = ol.pop()
                atomic.copy(hi, output=qhi)
                atomic.copy(lo, output=qlo)
                input_hi = A.alloc_buffer(
                    (rows + 2, blocks + 2, 1), "int8x64", scope=A.DDR, data=qhi.data
                )
                input_lo = A.alloc_buffer(
                    (rows + 2, blocks + 2, 1), "int8x64", scope=A.DDR, data=qlo.data
                )
                output_hi = A.alloc_buffer(
                    (rows, blocks, 1), "float32x64", scope=A.DDR, data=high.data
                )
                output_lo = A.alloc_buffer(
                    (rows, blocks, 1), "float32x64", scope=A.DDR, data=low.data
                )
                if use_mvm:
                    matrix = A.alloc_constant(matrix_weights, "int8x64")
                    resident = atomic.copy(matrix, scope=A.L1)
                    imc = A.alloc_imc((3 * (tile_blocks + 2), tile_blocks))
                    atomic.load_imc(buffer=resident, imc=imc, input_is_transposed=True)
                    packed_hi = A.alloc_buffer(
                        (height, 3 * (tile_blocks + 2)), "int8x64", scope=A.L1
                    )
                    packed_lo = A.alloc_buffer(
                        (height, 3 * (tile_blocks + 2)), "int8x64", scope=A.L1
                    )
                    product_hi = A.alloc_buffer(
                        (height, tile_blocks), "float32x64", scope=A.L1
                    )
                    product_lo = A.alloc_buffer(
                        (height, tile_blocks), "float32x64", scope=A.L1
                    )
                    for ty, tx in A.grid(rows // height, blocks // tile_blocks):
                        for plane in A.serial(3):
                            atomic.copy(
                                qhi[
                                    A.Ramp(height * ty + plane, 1, height),
                                    A.Ramp(tile_blocks * tx, 1, tile_blocks + 2),
                                ],
                                output=packed_hi[
                                    A.Ramp(0, 1, height),
                                    A.Ramp(
                                        plane * (tile_blocks + 2), 1, tile_blocks + 2
                                    ),
                                ],
                            )
                            atomic.copy(
                                qlo[
                                    A.Ramp(height * ty + plane, 1, height),
                                    A.Ramp(tile_blocks * tx, 1, tile_blocks + 2),
                                ],
                                output=packed_lo[
                                    A.Ramp(0, 1, height),
                                    A.Ramp(
                                        plane * (tile_blocks + 2), 1, tile_blocks + 2
                                    ),
                                ],
                            )
                        atomic.matmul(packed_hi, imc, output=product_hi)
                        atomic.matmul(packed_lo, imc, output=product_lo)
                        atomic.copy(
                            product_hi,
                            output=high[
                                A.Ramp(height * ty, 1, height),
                                A.Ramp(tile_blocks * tx, 1, tile_blocks),
                            ],
                        )
                        atomic.copy(
                            product_lo,
                            output=low[
                                A.Ramp(height * ty, 1, height),
                                A.Ramp(tile_blocks * tx, 1, tile_blocks),
                            ],
                        )
                else:
                    _convolution_hi = core.convolution(
                        input_hi,
                        weights,
                        stride=(1, 1),
                        dilation=(1, 1),
                        padding=(0, 0),
                        output=output_hi,
                    )
                    _convolution_lo = core.convolution(
                        input_lo,
                        weights,
                        stride=(1, 1),
                        dilation=(1, 1),
                        padding=(0, 0),
                        output=output_lo,
                    )
                h = A.alloc_buffer((rows, blocks), "float32x64", scope=A.L1)
                l = A.alloc_buffer((rows, blocks), "float32x64", scope=A.L1)
                result = A.alloc_buffer((rows, blocks), "float32x64", scope=A.L1)
                coefficient = A.alloc_constant(reconstruction, "float32x64")
                atomic.copy(high, output=h)
                atomic.copy(low, output=l)
                for r in A.grid(rows):
                    with A.Datapath():
                        sh = A.decl_stream("float32x64")
                        sl = A.decl_stream("float32x64")
                        o = A.decl_stream("float32x64")
                        with A.IFD(num=0):
                            for p in A.serial(blocks):
                                sh.push(h[r, p])
                        with A.IFD(num=1):
                            for p in A.serial(blocks):
                                sl.push(l[r, p])
                        with A.DPU():
                            v = A.array("float18x64", size=3)
                            for p in A.serial(blocks):
                                v[0] = A.cast(sh.pop(), "float18x64")
                                v[0] = v[0] * A.cast(coefficient[0], "float18x64")
                                v[1] = A.cast(sl.pop(), "float18x64")
                                v[1] = v[1] * A.cast(coefficient[1], "float18x64")
                                v[2] = v[0] + v[1]
                                o.push(v[2])
                        with A.ODR():
                            for p in A.serial(blocks):
                                result[r, p] = o.pop()
                atomic.copy(result, output=out)
            A.output(out)

    return Convolution


def worker(args):
    args.output.mkdir(parents=True, exist_ok=True)
    blocks = args.columns // PWORD
    x = (
        np.random.default_rng(42)
        .uniform(-1, 1, (args.rows + 2, (blocks + 2) * PWORD))
        .astype(np.float32)
    )
    expected = reference(x, args.columns)
    module = make_module(
        args.worker, args.rows, blocks, args.tile_blocks, args.tile_rows
    )
    timing = profile(
        module,
        [x.reshape(args.rows + 2, blocks + 2, PWORD)],
        cores=1,
        iterations=args.iterations,
        tiling_injection=False,
        out_dir=args.output / "build",
    )
    if len(timing.outputs) != 1 or timing.outputs[0].shape != (
        args.rows,
        blocks,
        PWORD,
    ):
        raise AssertionError(
            f"unexpected stencil output shapes: {[value.shape for value in timing.outputs]}"
        )
    actual = timing.outputs[0].reshape(args.rows, args.columns)
    error = np.abs(actual - expected)
    bound = error_bound(x, args.columns)
    if not np.all(np.isfinite(actual)) or np.any(error > bound):
        raise AssertionError(
            f"stencil error {error.max()} exceeds bound; worst error/bound={np.max(error / bound)}"
        )
    record = {
        "variant": args.worker,
        "rows": args.rows,
        "columns": args.columns,
        "status": "pass",
        "device_us": timing.us,
        "iterations": args.iterations,
        "cores": 1,
        "tile_rows": args.tile_rows,
        "tile_columns": args.tile_blocks * PWORD,
        "max_abs_error": float(error.max()),
        "error_roundings": float(error.max() / np.max(np.abs(expected)) / FLOAT18_EPS),
        "max_error_over_bound": float(np.max(error / bound)),
        "physical_input_bytes": x.nbytes,
        "output_bytes": actual.nbytes,
        "weight_bytes": (
            393216
            if args.worker == "shift_swizzle"
            else (
                mvm_weights(args.tile_blocks).nbytes
                if args.worker == "mvm"
                else 36864 if args.worker == "convolution" else 0
            )
        ),
    }
    stats_path = args.output / "build/perf_stats_alto_model_core_0.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text())["perf_stats"].get("device_main")
        if stats:
            record["device_samples"] = stats["num_samples"]
            record["device_std_us"] = stats["std_cycles"] / 800
    pools = json.loads((args.output / "build/model.atex.json").read_text())[
        "memory_pools"
    ]
    record["l1_workspace_bytes"] = sum(
        pool["size"] * pool["depth"]
        for pool in pools.values()
        if pool["memory"] == "l1"
    )
    record["l2_workspace_bytes"] = sum(
        pool["size"] * pool["depth"]
        for pool in pools.values()
        if pool["memory"] == "l2"
    )
    record["ddr_constant_bytes"] = sum(
        pool["size"] * pool["depth"]
        for name, pool in pools.items()
        if name == "ddr_constant"
    )
    if args.worker in ("halo_transpose", "shift_swizzle"):
        tiles = args.rows // args.tile_rows * blocks // args.tile_blocks
        record["explicit_halo_dma_bytes"] = (
            tiles
            * (
                (args.tile_rows + 2) * (args.tile_blocks + 2)
                + args.tile_rows * args.tile_blocks
            )
            * 256
        )
    (args.output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker",
        choices=[
            "direct_shift",
            "halo_transpose",
            "shift_swizzle",
            "convolution",
            "mvm",
        ],
    )
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--columns", type=int, default=256)
    parser.add_argument("--tile-blocks", type=int, default=4)
    parser.add_argument("--tile-rows", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "stencil-results",
    )
    args = parser.parse_args()
    if (
        args.rows <= 0
        or args.rows % 64
        or args.tile_rows <= 0
        or args.tile_rows % 64
        or args.rows % args.tile_rows
        or args.tile_blocks <= 0
        or args.columns <= 0
        or args.columns % (64 * args.tile_blocks)
        or args.iterations <= 0
    ):
        parser.error(
            "rows must be a positive multiple of tile-rows; tile-rows a positive multiple of 64; columns a positive multiple of 64*tile-blocks; iterations positive"
        )
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for variant in (
        "direct_shift",
        "halo_transpose",
        "shift_swizzle",
        "convolution",
        "mvm",
    ):
        folder = args.output / variant
        folder.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            variant,
            "--rows",
            str(args.rows),
            "--columns",
            str(args.columns),
            "--tile-blocks",
            str(args.tile_blocks),
            "--tile-rows",
            str(args.tile_rows),
            "--iterations",
            str(args.iterations),
            "--output",
            str(folder),
        ]
        with (folder / "run.log").open("w") as log:
            try:
                result = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                record = {
                    "variant": variant,
                    "rows": args.rows,
                    "columns": args.columns,
                    "status": "timeout",
                    "log": str(folder / "run.log"),
                }
                result = None
        if result is not None and result.returncode:
            record = {
                "variant": variant,
                "rows": args.rows,
                "columns": args.columns,
                "status": "failed",
                "exit_code": result.returncode,
                "log": str(folder / "run.log"),
            }
        elif result is not None:
            record = json.loads((folder / "result.json").read_text())
        results.append(record)
        print(json.dumps(record), flush=True)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(record["status"] != "pass" for record in results))


if __name__ == "__main__":
    sys.exit(main())
