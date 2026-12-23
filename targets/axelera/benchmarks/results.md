| Case | docc | Cores | I/O lower bound | Moved | Ratio | Runtime | Error | Axelera | Error | vs. Axelera |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RMSNorm 128 × 1024 | NumPy | 1 | 1028 KiB | 1028 KiB | 1.00× | 99.5 µs | 2.38 | 88.9 µs | 2.29 | 1.12× |
|  | NumPy | 2 | 1028 KiB | 1032 KiB | 1.00× | 82.1 µs | 2.38 |  |  | 0.92× |
| LayerNorm 128 × 1024 | NumPy | 1 | 1032 KiB | 1032 KiB | 1.00× | 124.3 µs | 3.43 | 100.9 µs | 3.54 | 1.23× |
|  | NumPy | 2 | 1032 KiB | 1040 KiB | 1.01× | 95.2 µs | 3.43 |  |  | 0.94× |
| Linear 128 × 512 × 512, NumPy | ozaki1:2 | 1 | 1536 KiB | 2564 KiB | 1.67× | 1132.8 µs | 3.15 | 78.5 µs | 26.22 | 14.43× |
|  | ozaki1:2 | 2 | 1536 KiB | 3078 KiB | 2.00× | 1957.5 µs | 3.15 |  |  | 24.94× |
|  | int8 | 1 | 1536 KiB | 1536 KiB | 1.00× | 586.2 µs | 24.48 |  |  | 7.47× |
|  | int8 | 2 | 1536 KiB | 2310 KiB | 1.50× | 1255.7 µs | 24.48 |  |  | 16.00× |
| Linear 128 × 512 × 512, PyTorch, prepared weights | ozaki1:2 | 1 | 1536 KiB | 1026 KiB | 0.67× | 240.3 µs | 4.45 | 78.5 µs | 26.22 | 3.06× |
|  | ozaki1:2 | 2 | 1536 KiB | 1540 KiB | 1.00× | 190.6 µs | 4.45 |  |  | 2.43× |
|  | ozaki1:1 (int8) | 1 | 1536 KiB | 770 KiB | 0.50× | 126.7 µs | 24.02 |  |  | 1.61× |
|  | ozaki1:1 (int8) | 2 | 1536 KiB | 1028 KiB | 0.67× | 110.4 µs | 24.02 |  |  | 1.41× |

I/O lower bound: a lower bound on the bytes any schedule moves between the cores' L1 and DDR or L2. Moved: what docc's module moves there. Runtime: median of the AI cores' cycle counters at 800 MHz on a Metis card. Error: in float18 roundings of the largest result. vs. Axelera: docc's runtime over Axelera's (below 1 is faster). Prepared weights: the bound counts the model as written, with float32 weights; the module reads them as int8 slices prepared on the host, a quarter of the bytes per slice, so it can move less than the bound.
