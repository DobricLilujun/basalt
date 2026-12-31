# Hy4-flash on Jetson AGX Thor 2 — pack tiers, context scaling, and what was measured

One Jetson AGX Thor dev kit (`thor.sedan.pro`, the machine the user calls **Thor 2**, reached from the ubadmin
box as `ssh thor2` = `sedanrobot2@10.6.32.16`), power mode `MAXN`, machine otherwise idle, one model at a time.

| | |
| --- | --- |
| Board | NVIDIA Jetson AGX Thor, `sm_110` (compute capability 11.0), 20 SMs |
| System | L4T R38, `Linux 6.8.12-tegra`, aarch64, CUDA 13.0.48, driver 580.00 |
| CPU | 14 Arm cores (`0x41:0xd83`), physical cores read from `topology/thread_siblings_list` |
| Memory | 122.8 GiB, **one pool shared by the CPU and the GPU** (no separate VRAM to fill) |
| Disk | NVMe WD PC SN5000S, 937 GiB |
| Engine | this fork, branch `thor/sm110-upstream` (upstream `jesdga95/basalt` merged into `thor/sm110`), `-DCMAKE_CUDA_ARCHITECTURES=110` |

## The pack tiers, and which one Thor can actually run

The user's table (the Hy4-flash pack list): a **SQ-64** pack wants 64 GiB of system RAM and 8, 12 or 16 GiB of
graphics card, **SQ-96** wants 96 GiB and 8 or 12 GiB, **SQ-128** wants 128 GiB and 8 or 12 GiB. On a Thor those
two columns are the same memory: its 122.8 GiB is one pool, so the honest question is *how much of the pack the
engine keeps in the pool* — the rest stays in the file and its experts stream from NVMe.

| Hy4-flash pack | file | weights read into the pool | fits a 122 GiB Thor | the tier it answers |
| --- | ---: | ---: | --- | --- |
| `Hy4-flash-NVFP4.basalt` (official) | 147.8 GiB | 77.8 GiB (+ ~7.2 GiB engine) | yes, with the routed experts that do not fit read from NVMe | SQ-96 |
| `Hy4-flash-Hybrid-25L-Q4_K-16L-Q3_K.basalt` | 139.7 GiB | 71.0 GiB (+ ~7.2 GiB engine) | yes, with more room left for the caches | SQ-64 to SQ-96 |
| `Hy4-flash-Hybrid-25L-Q5_K-16L-Q4_K-Q5_K.basalt` | 159.7 GiB | 91.0 GiB (+ ~7.2 GiB engine) | only tight, and the KV pool of a long context then has no room | SQ-96 to SQ-128 |
| `Hy4-flash-Hybrid-25L-Q6_K-16L-NVFP4.basalt` | 169.6 GiB | 100.0 GiB (+ ~7.2 GiB engine) | no: 192 GB of RAM is the card's own floor | SQ-128 |

So the two runs that answer "how fast, on this machine" are the official NVFP4 pack (the one every earlier Thor
Hy4 number was taken with) and the Q4_K/Q3_K hybrid (the smaller tier, the one that leaves the pool's room for a
256K–512K context).

## Context limit

`--max-context` for `hy4flash` runs from 1,024 to 1,048,576, so 262,144 and 524,288 are both inside the model's
own limit. The cache row of a position is 8.6 KB with `--kv fp8` and 14.6 KB with `--kv fp16`:

| | per position | 128K | 256K | 512K | 1M |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--kv fp8` | 8.6 KB | 1.1 GiB | 2.1 GiB | 4.3 GiB | 8.4 GiB |
| `--kv fp16` | 14.6 KB | 1.8 GiB | 3.6 GiB | 7.2 GiB | 14.3 GiB |

## What was already measured before this run (no need to take it again)

`docs/JETSON_THOR.md` carries the Thor rows of the `community-1` protocol, the 16K → 256K prefill scaling of the
two models that hold all of their experts in RAM, the `sm_110` fast-path ablation, the DGX Spark comparison, and
the basalt-against-Strata table on this same machine. For Hy4-flash the recorded cells are:

| run | prefill 16K | prefill 64K | decode |
| --- | ---: | ---: | ---: |
| Hy4-flash NVFP4, experts streamed from NVMe, `basalt-bench -p` | 482.0 | 479.0 | `conv` 25.7, `struct` 43.5, `prose` 23.8 |
| the same, against Strata's SQ-64 pack on this machine | 482.0 vs 325.0 | — | 31.0 vs 19.5 |
| the same, against the DGX Spark's community row | 482.0 vs 835.8 (0.58) | 479.0 vs 842.2 (0.57) | — vs 47.2 |

**Not measured before this run**: Hy4-flash past 64K (128K, 256K, 512K), Hy4-flash decode at a long context, the
second pack tier, and any of the `sm_110` switches tried on Hy4 (the fast paths recorded in `JETSON_THOR.md` were
built for `qwen4exp` and `inkling2`, never for `hy4flash`). Those are what this page adds.

## This run

(sections below are filled by the measurements: `basalt-bench` invocations, the context ladder, the switch
ablation, the serving swap.)
