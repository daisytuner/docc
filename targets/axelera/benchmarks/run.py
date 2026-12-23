"""Runs the benchmark's cases on a Metis card and prints, per case, each implementation's time and error, and for
docc's modules the bytes they move between the cores' L1 and DDR or L2 against the I/O lower bound.

    cd targets/axelera/benchmarks && python run.py [cases] [--json r.json] [--markdown r.md]
    python run.py --from a.json b.json --markdown r.md

--markdown writes the results as one table, each docc module against Axelera's op for the case; --from renders the
results of earlier runs, for instance of cases run in processes of their own, without running anything.

Run it from inside a git repository (the profiler records the commit), serially, with no other program on the card.
"""

import argparse
import json

from ops import CASES, REFERENCE


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "cases", nargs="*", help=f"of {', '.join(CASES)}; all by default"
    )
    parser.add_argument("--json", help="also write the rows to this file")
    parser.add_argument("--markdown", help="also write the results table to this file")
    parser.add_argument(
        "--from", dest="sources", nargs="+", help="render these --json results instead"
    )
    args = parser.parse_args()
    if unknown := set(args.cases) - set(CASES):
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")

    results = {}
    if args.sources:
        for source in args.sources:
            with open(source) as f:
                results.update(json.load(f))
        with open(args.markdown or "/dev/stdout", "w") as out:
            out.write(markdown(results))
        return
    for name in args.cases or CASES:
        rows = CASES[name]()
        results[name] = [
            {
                "implementation": i,
                "cores": c,
                "us": us,
                "roundings": e,
                "traffic": vars(t) if t else None,
            }
            for i, c, us, e, t in rows
        ]
        print(f"\n{name}: {' '.join(CASES[name].__doc__.split()).split('. ')[0]}.")
        print(
            f"  {'implementation':40s} {'cores':>5s} {'us':>9s} {'error':>7s} "
            f"{'bound KiB':>10s} {'moved KiB':>10s} {'ratio':>6s}"
        )
        for implementation, cores, us, error, traffic in rows:
            time = f"{us:9.1f}" if us is not None else f"{'-':>9s}"
            moved = (
                f"{traffic.bound_l1 / 1024:10.1f} {traffic.l1 / 1024:10.1f} "
                f"{traffic.l1 / traffic.bound_l1:6.2f}"
                if traffic
                else f"{'-':>10s} {'-':>10s} {'-':>6s}"
            )
            print(f"  {implementation:40s} {cores:5d} {time} {error:7.2f} {moved}")
    if args.json:
        with open(args.json, "w") as out:
            json.dump(results, out, indent=1)
    if args.markdown:
        with open(args.markdown, "w") as out:
            out.write(markdown(results))
        print(f"\nwrote {args.markdown}")


CASE_NAMES = {
    "rms_norm": "RMSNorm 128 × 1024",
    "layer_norm": "LayerNorm 128 × 1024",
    "linear": "Linear 128 × 512 × 512, NumPy",
    "linear_prepared": "Linear 128 × 512 × 512, PyTorch, prepared weights",
}


def markdown(results):
    """One row per docc module: the I/O lower bound at the cores' L1, the bytes the module moves there and their
    ratio, its time and error, and the time and error of Axelera's op for the case."""
    lines = [
        "| Case | docc | Cores | I/O lower bound | Moved | Ratio | Runtime | Error | Axelera | Error | vs. Axelera |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in results.items():
        reference = next(
            r
            for r in results[REFERENCE.get(name, name)]
            if r["implementation"].startswith("axelera")
        )
        first = True
        for row in rows:
            if row is reference:
                continue
            t = row["traffic"]
            bound = f"{t['bound_l1'] / 1024:.0f} KiB" if t else "–"
            moved = f"{t['l1'] / 1024:.0f} KiB" if t else "–"
            ratio = f"{t['l1'] / t['bound_l1']:.2f}×" if t else "–"
            us = f"{row['us']:.1f} µs" if row["us"] else "–"
            versus = (
                f"{row['us'] / reference['us']:.2f}×"
                if row["us"] and reference["us"]
                else "–"
            )
            ax_us = f"{reference['us']:.1f} µs" if first and reference["us"] else ""
            ax_err = f"{reference['roundings']:.2f}" if first else ""
            label = (
                row["implementation"]
                .removeprefix("docc")
                .strip(" ,")
                .removeprefix("torch, prepared ")
                or "NumPy"
            )
            lines.append(
                f"| {CASE_NAMES.get(name, name) if first else ''} | {label} | {row['cores']} | {bound} | {moved} "
                f"| {ratio} | {us} | {row['roundings']:.2f} | {ax_us} | {ax_err} | {versus} |"
            )
            first = False
    lines.append("")
    lines.append(
        "I/O lower bound: a lower bound on the bytes any schedule moves between the cores' L1 and DDR or L2. Moved: what "
        "docc's module moves there. Runtime: median of the AI cores' cycle counters at 800 MHz on a Metis card. "
        "Error: in float18 roundings of the largest result. vs. Axelera: docc's runtime over Axelera's (below 1 is "
        "faster). The bound is of the program the scheduler plans, in bytes: with Ozaki's int8 slices, prepared on the host for "
        "PyTorch's weights."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
