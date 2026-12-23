#!/usr/bin/env bash
# Streams what the Metis card itself logs while a demo runs, in a terminal of its own:
#
#     ./watch_card.sh            # Ctrl-C to stop
#
# The system controller logs loading the program onto the AI cores and starting it; AI core 0 logs the units each
# datapath configures (IFDs, DPU, ODR, MVM) and its DMA transfers; under the profiler, each run's cycles, shown in µs
# at 800 MHz as well. Every few seconds the cores' temperatures.
set -euo pipefail

PYTHONUNBUFFERED=1 axlogdevice --alog 0 --alog-level 0:inf --slog --slog-level inf | python3 -u -c '
import re, sys

MHZ = 800
shown = re.compile(
    r"Start job|Load ELF|frequency to|Load command \(d_(ifd|dpu|odr|mvm)|Start DMA transfer|Task stream executed"
    r"|Command queue executed|core_temps"
)
cycles = re.compile(r"ai_core_kernel_\d+ (\d+) cycles")
temperatures = 0
for line in sys.stdin:
    line = line.rstrip("\n")
    if run := cycles.search(line):
        print(f"{line}   ({int(run.group(1)) / MHZ:.1f} us)")
    elif shown.search(line):
        if "core_temps" in line:
            temperatures += 1
            if temperatures % 5 != 1:
                continue
        print(line)
'
