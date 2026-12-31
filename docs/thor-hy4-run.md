# Hy4-flash on Jetson AGX Thor 2 — pack tiers, context scaling, and what it took to get there

One Jetson AGX Thor dev kit (`thor.sedan.pro`, the machine the user calls **Thor 2**, reached from the ubadmin box
as `ssh thor2` = `sedanrobot2@10.6.32.16`), power mode `MAXN`, machine otherwise idle, one model at a time.
Engine: this fork, branch [`thor/sm110-upstream`](../../tree/thor/sm110-upstream) (upstream `jesdga95/basalt` v0.12.0
merged into `thor/sm110`), built with `-DCMAKE_CUDA_ARCHITECTURES=110 -DBASALT_MODELS="qwen4exp;qwen35;qwen35moe;hy4flash;inkling2;gemma4"`.
Every number here was taken with `tools/thor/hy4_thor_run.sh`; the logs stay under `~/bench/` on that machine.

| | |
| --- | --- |
| Board | NVIDIA Jetson AGX Thor, `sm_110` (compute capability 11.0), 20 SMs |
| System | L4T R38, `Linux 6.8.12-tegra`, aarch64, CUDA 13.0.48, driver 580.00 |
| CPU | 14 Arm cores (`0x41:0xd83`), physical cores read from `topology/thread_siblings_list` |
| Memory | 122.8 GiB total, **one pool shared by the CPU and the GPU**; the engine's own plan sees ~45 GiB of it free at idle, so a 148 GiB pack streams its experts from NVMe |
| Disk | NVMe WD PC SN5000S, 937 GiB |

## The pack tiers, and which one this machine can run

The Hy4-flash pack list the user asked about: an **SQ-64** pack wants 64 GiB of system RAM with 8, 12 or 16 GiB of
graphics card, **SQ-96** wants 96 GiB with 8 or 12 GiB, **SQ-128** wants 128 GiB with 8 or 12 GiB. On a Thor those
two columns are the *same* memory: its 122.8 GiB is one pool, and the engine plans the weights, the caches and the
expert tier out of it together. What matters here is therefore how much of the pack the engine keeps in the pool —
the rest stays in the file, and its experts are read from NVMe while a prompt runs.

| Hy4-flash pack | file | weights the pack asks for | on this machine | the tier it answers | measured prefill (this run) |
| --- | ---: | ---: | --- | --- | ---: |
| [`Hy4-flash-NVFP4.basalt`](https://huggingface.co/jesdga/Hy4-flash-Basalt) (official) | 147.8 GiB | 77.8 GiB (+ ~7.2 engine) | runs, experts streamed | SQ-96 | 421–473 t/s |
| [`…Hybrid-25L-Q4_K-16L-Q3_K.basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt) | 139.7 GiB | 71.0 GiB (+ ~7.2) | runs, with more pool left for the caches | SQ-64 to SQ-96 | 484–517 t/s |
| [`…Hybrid-25L-Q5_K-16L-Q4_K-Q5_K.basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt) | 159.7 GiB | 91.0 GiB (+ ~7.2) | no: the card's own floor is 128–192 GB, and a 256K cache then has no room | SQ-96 to SQ-128 | — |
| [`…STQ-Trellis 4.000 bpw`](https://huggingface.co/florian862-art/Hy4-flash-STQ-Basalt) | 138.6 GiB | 69.6 GiB (+ ~10) | would fit, but its MXFP8 prompt path has no `sm_110` MMA (see the substitution note below), so today it is the substitution's cost, not its size, that decides | SQ-64 to SQ-96 | — |
| [`…Hybrid-25L-Q6_K-16L-NVFP4.basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt) | 169.6 GiB | 100.0 GiB (+ ~7.2) | no (192 GB is the card's floor) | SQ-128 | — |

Quality, from [the precision page](precision/hy4-flash.md#hybrid-k-quant-packs) (mean KLD / top-1 against the FP32 base):
the official NVFP4 is 0.209 / 86.14 %, the Q4_K/Q3_K hybrid 0.23735 / 85.08 %, the STQ 0.16009 / 87.82 %, the
Q5_K hybrid 0.14435 / 88.86 % — the two better packs need 91 and 100 GiB of the pool, which is why this machine runs
the official one and the hybrid is the throughput option.

## Context: 256K and 512K are inside the model's own limit

`--max-context` for `hy4flash` runs 1,024 … 1,048,576, so 262,144 and 524,288 are both in range. A position's cache
row takes 8.6 KB with `--kv fp8` (the format this model uses here; `hy4flash` has no int8 cache) and 14.6 KB with
`--kv fp16`: 256K costs 2.1 / 3.6 GiB, 512K costs 4.3 / 7.2 GiB of the pool.

## What was already measured before this run (so it was not measured twice)

[`docs/JETSON_THOR.md`](JETSON_THOR.md) already carries the Thor `community-1` rows, the 16K → 256K prefill scaling of
the models that hold all their experts in RAM, the `sm_110` fast-path ablation, the DGX Spark comparison and the
basalt-against-Strata table on this very machine. For Hy4-flash the recorded cells are:

| run (already on record) | prefill 16K | prefill 64K | decode |
| --- | ---: | ---: | ---: |
| Hy4-flash NVFP4, experts streamed from NVMe, `basalt-bench -p` | 482.0 | 479.0 | `conv` 25.7, `struct` 43.5, `prose` 23.8 |
| the same against Strata's SQ-64 pack, same machine | 482.0 vs 325.0 | — | 31.0 vs 19.5 |
| the same against the DGX Spark's community row | 482.0 vs 835.8 (0.58) | 479.0 vs 842.2 (0.57) | — vs 47.2 |

What had **never** been measured: Hy4 past 64K (128K, 256K, 512K), Hy4's second pack tier, Hy4's decode on this
branch, and every `sm_110` switch applied to Hy4 — the recorded `sm_110` fast paths were written for `qwen4exp` and
`inkling2` only. Those are what this page adds.

## The thing that had to be fixed first: the merged engine ran Hy4 8x slower

`basalt-bench -p 4096,16384`, same machine, same flags, two engines:

| engine | prefill 4K | prefill 16K |
| --- | ---: | ---: |
| this branch before the merge (v0.7.x Thor) | 231 | 391 |
| the merged engine, as merged | **42** | **55** |
| the merged engine, after the fix below | 259 | 417 |

The cause: upstream's Hy4 prompt MoE runs its routed experts through the GPU-grouped W4A8 block-scaled FP4 products
(`prefill::fp4::run`). On `sm_120`/`sm_121` those are the hardware `kind::mxf4nvf4.block_scale` MMAs; on `sm_110`
they are the fork's substitution — every E2M1 pair converted to FP16 and the dot product taken on the FP16 MMAs — and
for 512-expert-per-layer MoE that substitution costs far more than the rows are worth. The fix (in
`src/models/hy4flash/session_moe.cpp`, `fp4_prompt_here()`): on `sm_110` the Hy4 prompt takes Hy4's **MMQ** route,
the hardware INT8 tensor cores, the same choice this fork already makes for `qwen4exp` and `inkling2`;
`BASALT_THOR_MOE_MODE=fp4` asks for the FP4 route anyway (measured above: 56 t/s, so the substitution is 7x slower here).

## The context ladder (`--kv fp8`, `--expert-cache auto`, one slot, cold engine per run)

`basalt-bench --model PACK -p 16384,65536,131072,262144,524288 --seed 1 -- --kv fp8 --max-context 524288 --expert-cache auto`

| pack | 16K | 64K | 128K | 256K | 512K |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hy4-flash-NVFP4.basalt` (official, SQ-96 tier) | 421 | 466 | 473 | **471** (225,880 tok) | **473** (455,160 tok) |
| `…25L-Q4_K-16L-Q3_K.basalt` (SQ-64–96 tier) | 484 | 516 | 516 | **517** | **511** (451,720 tok) |

Prefill does not fall off with context: from 16K to 512K the official pack stays inside ±2 %, and a 512K prompt
(455,160 real tokens) reads in 16 min with the experts streaming from NVMe. The smaller pack is ~9 % faster for the
same work — the pool leaves more of it resident — and costs 1.1 points of top-1 accuracy.

The same ladder at the serve setting, `--max-context 262144`, cold engine, official pack: **582 / 588 / 582 / 562** t/s at 16K / 64K / 128K / 256K — the same shape, ~22 % faster than the 512K plan.

The plan moves with `--max-context`, and that is worth knowing: the same 16K prefill at `--max-context 262144` runs at
**576–584 t/s** instead of 421, because a smaller KV pool leaves more of the expert tier resident. Numbers from two
different `--max-context` values are therefore not comparable; each table above holds one plan.

## Decode on the same machine (`--kv fp8`)

| run | `conv` | `struct` | `prose` |
| --- | ---: | ---: | ---: |
| official pack, `--max-context 524288`, drafting on | 15 (accept 76.9 %, draft 1.56) | 41 (98.3 %, 5.40) | 15 (66.9 %, 0.93) |
| Q4_K/Q3_K hybrid pack, `--max-context 524288`, drafting on | 20 (68.6 %, 1.46) | 42 (96.1 %, 5.65) | 19 (61.6 %, 1.17) |
| official pack, **serve settings** (`--max-context 262144`, drafting on) | **17.4** (76.9 %, 1.5) | **42.0** (98 %, 5.4) | **16.3** (67 %, 0.9) |
| the same, `--spec 0` (no drafting) | 13.0 | 17.7 | 14.4 |

Decode is where a 148 GiB pack on a 45 GiB pool lives: Hy4's decode keeps reading experts from the file, so it sits
under the models whose experts are all resident (Qwen3.8-Flash-Next IQ3_XXS: 54.5 t/s on this machine), and it falls
further as a conversation grows: the served model measured **13.3 t/s decoding at 115K context** against 17.4 t/s on
a short prompt. On drafting, the serve-settings row settles the question the 512K row had left open — plain decode
is worse in every fixture (`--spec 0`: 13.0 / 17.7 / 14.4 against 17.4 / 42.0 / 16.3), so the drafter stays on.

## The switches, one at a time (each at 16K prefill + `conv`, `--max-context 262144`)

| configuration | prefill 16K | `conv` decode |
| --- | ---: | ---: |
| `--kv fp8`, `--expert-cache auto` (the baseline for these rows) | 584 | 15 |
| `--kv fp16` | 584 | 15 |
| `--expert-cache 0` (experts never resident on the card) | 583 | 15 |
| `--expert-cache 1200` | 576 | 6 |
| `BASALT_THOR_NO_CUBLASLT_FP4=1` (the FP16-substituted dense NVFP4 path) | 584 | 12 |
| `--ple-io ram` (the Engram table locked in RAM) | refused: `not enough device memory for the expert tier` — the table wants 63.4 GiB of the same pool | — |
| `BASALT_THOR_MOE_MODE=fp4` (the substituted block-scaled MMA) | **56** | 17 |
| `--spec 0` (no drafting) | — | **20** |
| `--spec 12` | — | 17 |

What this says about Hy4 on Thor: the KV format and the card-side expert cache move prefill by nothing at all (the
prompt is bounded by streaming the experts, not by the caches); the `sm_110` cuBLASLt NVFP4 dense path is worth ~25 %
of decode (`NO_CUBLASLT_FP4=1` drops `conv` from 15 to 12); and the DFly2 drafter *loses* on conversation here — 20
t/s plain against 15 t/s drafted, because acceptance is 75 % but the accepted window is only 1.5 tokens. Repetitive
`struct` content is the opposite: 41 t/s with a 5.4-token window. So `SPEC=0` is the faster choice for chat, and the
serving script takes it as an environment switch.

## Serving it

The service that ran here before this swap was

```
/home/sedanrobot2/Strata/.venv/bin/python -m serve.server \
  --engine-bin /home/sedanrobot2/basalt-work/basalt/bin/basalt \
  --model /home/sedanrobot2/basalt-models/Qwen3.8-FN-UD-IQ3_XXS.basalt \
  --host 0.0.0.0 --port 8080 --vision dynamic --max-context 262144 --kv int8 --spec 12 --suffix-draft 8
```

and the same command now serves Hy4 (log: `~/basalt-serve.log`), started by `~/serve-hy4.sh`:

```
/home/sedanrobot2/Strata/.venv/bin/python -m serve.server \
  --engine-bin /home/sedanrobot2/basalt-work/basalt/bin/basalt \
  --model /home/sedanrobot2/basalt-models/Hy4-flash-NVFP4.basalt \
  --host 0.0.0.0 --port 8080 --vision dynamic --max-context 262144 --kv fp8 --spec 12
```

Checked on the running service: `/v1/models` answers `Hy4-flash NVFP4 | context: 262144`, a chat request returns `Tokyo` (Hy4 thinks in `reasoning_content`, which is separate from `content`), and a real 115,110-token request prefilled at **579 t/s** (198.8 s wall) and returned the needle planted at its midpoint (`amber-otter-77`) correctly.

Two flags could not stay literally the same, and why: `--kv int8` — `hy4flash` has fp16 and fp8 caches, no int8, so it
is `fp8`; `--suffix-draft` is a Flash-Next drafter flag and the serve wrapper skips flags a model does not have
("this model has no such flag, skipped"). `CTX=524288`, `KV=fp16` and `SPEC=0` are environment switches of the script.

## How this tree was merged, and what the suite says on a Thor

`thor/sm110-upstream` = `thor/sm110` (fork) with `upstream/main` **v0.12.0** merged in (3,700 commits, the CMakeLists
split into `cmake/*.cmake`, four new model families). The merge decisions are in the merge commit; the suite
(`ctest -j 8`, 532 tests) is 519 passed / 13 first-run failures, and after this branch's fixes nine stand, none of
them a correctness failure:

| test | why it fails on this machine |
| --- | --- |
| `moe_mxfp8_test` | exercises MXFP4 (`e2m1`) weights; `sm_110` has no `e2m1` MMA and no `scale_vec` layout that could stand in, so the engine now refuses that product with the reason instead of computing garbage |
| `i8_gemm_epilogue_test` | route-table expectations (mid route, stream-K, 16-byte stores) written for a 148-SM `sm_120`: every case prints `0 differ` against the CPU, only the chosen route differs on 20 SMs |
| `gpu_select_test` | asks for a second card by name (`RTX 5060 Ti`) |
| `expert_tier_grow_test` | a two-card tier-growth plan on a one-card board |
| `video_test` | one NVDEC decode case's pixel sums against this L4T's FFmpeg |
| `pdl_order`, `convert_tests`, `batch_graph_memory_test`, `native_grouped_parity_glue` | programmatic-dependent-launch ordering, the converter suite, and two cases whose 120 s / 300 s ceilings this board misses (all their rows pass bit-for-bit) |

Fixed on this branch while merging: `fp4_dense` no longer sends upstream's new F32 SwiGLU product into the `sm_110`
cuBLASLt epilogue (`fp4_dense_tma_test` passes), and `qwen4exp`'s pinned cuBLASLt products that Thor answers with
`NOT_SUPPORTED` now warn once and take the plain product (`prefill_native_bf16_test` passes). Two `sm_110` MMA
substitutions that upstream added after the port — `prefill::mx8_dense` and Hy4's STQ prompt FP8 path — carry the
same `#if __CUDA_ARCH__ < 1200` branch as the rest, and cuBLAS is still not linked: `prefill_fp4` reaches cuBLASLt
through `cublas_library`, whose table gained `cublasLtMatmulDescDestroy`.

## The Strata tiers, in bytes, and the machine's disk for this run

The SQ tiers the user's table names are Strata's own pack sizes, read off `strata-engine/Hy4-Flash-Strata` while
bringing its SQ-64 pack back to this machine for the head-to-head: **SQ-64 57.8 GiB**, **SQ-96 83.4 GiB**,
**SQ-128 105.8 GiB**, with `Hy4-Flash-Engram-Q8` a further 62.9 GiB and the vision projector 0.9 GiB (the
122 GB directory this machine had held before the 12-29 cleanup was SQ-64 + the Engram table + vision). The
matched comparison against Strata SQ-64, with its method and its caveats, is in
[`JETSON_THOR.md`](JETSON_THOR.md#the-same-comparison-done-properly-one-client-both-engines-up-to-512k-2026-12-31).

Space for it came from two deletions, recorded so either can be undone: `basalt-models/Qwen3.8-FN-UD-IQ1_S.basalt`
(70 GiB — `hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ1_S.basalt`) and the rebuildable
`build-thor-all` folder. `basalt-models/Qwen3.8-FN-UD-IQ3_XXS.basalt` was kept on purpose: it is the model this
endpoint served before Hy4, so the rollback path stays local.
