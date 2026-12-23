# Axelera target

`target="axelera"` compiles for Axelera's AI processors (Metis): docc generates an AxScript module, which Axelera's
alto builds for the card and the Axelera runtime runs (`docc.axelera.device`). The target keeps only what is specific
to the hardware: its processor models ([processor-models](processor-models)), legality checks and the AxScript code
generator. Scheduling is docc's: the target plans with a `RemoteSDFGScheduler` and realizes the plan with docc's
transformations (see [scheduling](include/docc/target/axelera/scheduling/sdfg_scheduler.h)).

## Building

The target builds with docc (`DOCC_BUILD_TARGET_AXELERA`, on by default) and is part of docc's Python package:
`docc.axelera` holds the runtime and, with docc's PyTorch frontend, the preparation of torch programs' weights
(`docc.axelera.register_docc_plugin()`). Building and running modules needs Axelera's Voyager SDK (alto and the
runtime); `DOCC_AXELERA_PYTHON` names its interpreter if docc runs in another one, `DOCC_AXELERA_ARCH` (or the option
`axelera.arch`) the generation and `DOCC_AXELERA_DEVICE` the card.

## Planning server

The target plans each program on a planning server: the scheduler sends it a copy of the program and the target's
constraints (`POST <server>/plan_sdfg`) and realizes the schedule it answers with (see
`sdfg::scheduling::planning_rpc_context`). With a docc access token (`DOCC_JOB_TOKEN`, `DOCC_ACCESS_TOKEN` or
`~/.config/docc/token`), the docc backend plans; `RPC_SERVER` overrides the server and `SDFG_PLAN_RPC_CONFIG` names a
JSON file (`SERVER`, `ENDPOINT`, `HEADERS`) that overrides either. Without a token, docc plans on a local server at
`http://localhost:8080/docc`.

## Tests

- `tests`: the C++ tests (`docc-target-axelera_test`, with `SDFG_BUILD_TESTS`). Those that plan skip unless a
  planning server answers.
- `python/tests`: the card tests. They build every module with alto and run it on a card of the generation they
  compile for, and plan on the planning server; without either, pytest stops at the start. Run them from that folder,
  one test at a time on the card: `python -m pytest codegen ops dataflow models`.
- `benchmarks`: docc's modules against the Voyager SDK's hand-written AxScript ops and npbench on the card (see its
  [README](benchmarks/README.md)); `pytest benchmarks/test_npbench.py benchmarks/test_stencils.py` checks the harness
  without a card.

CI runs the C++ tests with docc's unit tests (`.github/workflows/unit_tests_linux.yml`), and the card tests, the
harness's tests and npbench on a runner with a Metis card (`.daisy/benchmarks_axelera.yml`).
