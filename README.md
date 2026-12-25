# NemoChonk-Nano-95B-A7B (512K Configured / 480K Measured) on a Single AMD RX 6900 XT (RDNA2, 16 GiB)

Empirical optimization, HIP KFD VMM stabilization, asymmetric KV quantization measurements, and Linux serving configuration for **Mistral 5 NemoChonk Nano (`NemoChonk-Nano-95B-A7B`, Compact pack)** at **512K (`524,288`) configured / 480K (`491,520`–`499,825`) measured context** on a single 16 GiB AMD RDNA2 card (`gfx1030`, Linux ROCm/HIP).

- **Source fork & branch:** [`unixyo/Strata` (`research/nemochonk-rdna2-512k-20261225`)](https://github.com/unixyo/Strata/tree/research/nemochonk-rdna2-512k-20261225) *(based on `Niko1221/Strata@69332f6`, `v0.2.36.1` + RDNA2 opt branch `1f1d5ab` + 512K long-context branch `b7472f1`)*
- **Upstream benchmark / scope check:** [`Niko1221/Strata#11490`](https://github.com/Niko1221/Strata/issues/11490)

> **Transparency note:** Single-machine, custom-build RDNA2 research archive — not stock `main` and not a prebuilt release. Raw benchmark JSONs, sanitized engine logs, fixture generators, KL recomputation output, and the standalone CPU fault-injection runner are included in `results/`, `config/`, and `scripts/`.

---

## 1. Hardware, Software & Model Stack

| Component | Details |
|---|---|
| **GPU** | AMD Radeon RX 6900 XT (`gfx1030`, 15.984 GiB VRAM, PCIe 4.0 x16, measured pinned H2D `28.3 GB/s`) |
| **CPU / RAM** | AMD Ryzen 7 7800X3D (8C/16T), 64 GB DDR5 (`60.68 GiB` usable; Linux TTM `pages_limit = 7,953,455` → 76% auto pinned cap `23.06 GiB`) |
| **Storage** | WD_BLACK SN850X NVMe |
| **OS / ROCm** | Ubuntu 26.10, kernel `7.3.0-15-generic`, ROCm/HIP `7.15.0`, Clang `22.1.8` |
| **Model pack** | `Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` (`35.533 GiB` — same Compact `.strata` pack size/layout as official Compact; weights are the Heretic-Uncensored derivative) |
| **Sidecars** | Official `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.00 GiB`, `0.354 GiB` VRAM) + `NemoChonk-Nano-95B-A7B-Vision.strata` (`--vision-mode cpu`, `+0.00 GiB` pre/post VRAM delta, `1.75 GiB` RAM) |

### Milestone Commit Provenance

| Artifact / Measurement | Commit | Binary SHA-256 (if applicable) |
|---|---|---|
| Current `HEAD` (`vmmtest` 3×, Cleanroom, CPU fault-inject 10/10, `pytest` 84) | `b7472f1` | `eca29baf2fd627bbf91e4f27e9979c2b9b9ec913a2c565968352cb35ef4905df` |
| Live HTTP E2E (`results/res_live_e2e.json`, `NCX_RESERVE_GIB=0.85`) | `bd539d2` | `3ba9b8ec38766728a10d7e1dcfd7be44f742f80aac5bdff6a867d9d577c1a91a` |
| Live 95B `480K→reset→4097→128K→reset→480K` regrowth + `k8v4+idx_bf16` Gate 1 KL + P0-1 16K/270K MR check | `7c8a691` | `fa7c3d11413bab0dcc169d309ba8f45a83ce5abd27528e25df30f306c51ecd3a` |
| 512K `k8v4` speed table rows + Gate 1/2/3 runs | `f4e6bc4` | `3beaa58259a6d555ffcd0523b5eda4fab4c547b2f357e3996539aba865f7486f` |
| Earlier baseline / Phase 2B speed rows | `eddca54` / `93c0548` / `9545026` | Milestone builds (pre-SHA embedding in older JSONs) |
| Separate short/medium 4K/16K corpus run | `e4622e1` / `1f1d5ab` | `d4d17aed...` (`rdna2-opt-20261222`, prior to 512K long-context work) |

---

## 2. Measured Performance

### 2.1 Short/Medium Context (`rdna2-opt-20261222` @ `e4622e1`, separate 16K real-corpus bench, auto TTM `23.06 GiB` pinned)
- **4K prefill (`n=5` median):** `1,868.6 tok/s` (`2.19 s`, 0/5 stalls); `serve` TTFT `1,891–1,904 tok/s`
- **16K prefill (`n=5` median):** `2,020.5 tok/s` (`8.11 s`, 0/5 stalls; `2,039.2 tok/s` at `--ram-gib 24`); `serve` TTFT `1,860.7 tok/s`
- **Decode (DMTP-5 ON, real corpus):** `96.68 tok/s` greedy (`MTP 51.5%`) / `67.93 tok/s` sampled (`MTP 59.0%`)

### 2.2 512K-Configured Speed & Reset Table (`scripts/step1_bench.py speed`, `--ctx 524288 --elastic 1 --dmtp5`, `temp=1.0, top_p=1.0, min_p=0.005`, `--gen 64`, default `1.35 GiB` reserve, **`n=1` per row**)

> **Baseline note:** Row 1 (`eddca54`) is the pre-longctx snapshot on our local RDNA2 opt branch (`rdna2-opt-20261222`), **not** stock upstream `main` (stock `main` was not benchmarked at 512K). All 6 milestone runs are shown, including slower runs (`Phase 2B-3` and `k8v4+idx_fp8_g64` Run 1).

| Config & Raw JSON (Commit) | 512K KV+idxK | Startup RSS | 4K PP / TG (hit) | 32K PP / TG (hit) | 128K PP / TG (hit) | 256K PP / TG (hit) | 480K (491K) PP / TG (hit) | Reset TG (VRAM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-longctx Baseline `512K Q8_0 el=1` (`res_speed_512k_q8_el1_dmtp.json`, `eddca54`) | 3.125 GiB | 25.54 GiB | 1,723.2 / 29.6 (0.689) | 1,499.9 / 42.6 (0.682) | 1,392.0 / 38.0 (0.679) | 771.3 / 37.1 (0.712) | 336.2 / 28.2 (0.670) | 42.1 (11.91G) |
| Phase 2B-2 `512K Q8_0 el=1` (`res_speed_p2b_512k_q8_el1_dmtp.json`, `93c0548`) | 3.125 GiB | 24.07 GiB | 907.5† / 45.4 (0.792) | 1,575.5 / 44.1 (0.787) | 1,610.2 / 35.9 (0.799) | 1,038.1 / 31.7 (0.782) | 1,195.6 / 27.1 (0.674) | 45.8 (14.94G) |
| Phase 2B-3 `512K Q8_0 el=1` (`res_speed_p2b3_512k_q8_spec1.json`, `9545026`) | 3.125 GiB | 24.07 GiB | 1,750.5 / 38.4 (0.792) | 942.2† / 41.3 (0.779) | 1,421.1 / 37.8 (0.801) | 717.8 / 38.3 (0.749) | 933.3 / 28.8 (0.673) | 40.7 (14.94G) |
| **`k8v4 + idx_bf16`** (`res_speed_p2c_512k_k8v4_idxbf16_spec1.json`, `f4e6bc4`) | 2.625 GiB | 23.49 GiB* | 1,705.8 / 53.6 (0.804) | 887.7† / 50.2 (0.806) | 1,642.2 / 45.5 (0.797) | 1,434.8 / 47.4 (0.736) | 1,197.7 / 36.3 (0.667) | 38.0 (14.94G) |
| `k8v4 + idx_fp8_g64` Run 1 (`res_speed_p2c_512k_k8v4_idxfp8_spec1.json`, `f4e6bc4`) | 2.141 GiB | 24.07 GiB | 1,768.5 / 54.5 (0.812) | 1,758.7 / 57.2 (0.811) | 1,580.9 / 40.5 (0.792) | **1,439.6** / 42.5 (0.727) | 1,084.6 / 35.7 (0.690) | 33.6 (14.94G) |
| `k8v4 + idx_fp8_g64` Run 2‡ (`res_speed_p2c_512k_k8v4_idxfp8_spec2.json`, `f4e6bc4`) | 2.141 GiB | 24.07 GiB | 1,797.2 / 56.1 (0.814) | 1,762.2 / 53.5 (0.803) | 1,640.9 / 48.8 (0.803) | 1,439.2 / 48.9 (0.794) | 1,197.6 / 39.2 (0.719) | 37.9 (14.94G) |

- (`†`) Observed single-point prefill dip outliers; root cause uninstrumented.
- (`*`) Startup RSS; `k8v4 + idx_bf16` rose to `24.00 GiB` during the run.
- (`‡`) `--spec` is Boolean in `ncx_serve.inc`; Run 1 (`--spec 1`) and Run 2 (`--spec 2`) execute the identical code path and illustrate run-to-run variance.
- **Matched-harness 480K gain (262K→491K 229,376-token increment, `--gen 64`, exact per-config pairing):**
  - `k8v4 + idx_bf16`: **`3.56×` PP** (`336.23 → 1,197.69 tok/s`), **`1.29×` TG** (`28.16 → 36.31 tok/s`), **PCIe expert upload `-62.09%`** (`1,178.68 → 446.81 GiB`, copies `554,345 → 211,599`), cumulative PP `944.25 → 377.43 s` (**`2.50×`**).
  - `k8v4 + idx_fp8_g64` (Run 1 / Run 2): **`3.23×–3.56×` PP** (`1,084.62–1,197.60 tok/s`), **`1.27×–1.39×` TG** (`35.73–39.24 tok/s`), **PCIe expert upload `-62.74%`** (`1,178.68 → 439.12 GiB`, copies `554,345 → 208,063`), cumulative PP `944.25 → 361.06–383.33 s` (**`2.46×–2.62×`**).
- **Separate 480K long-generation stress (Gate 3, `f4e6bc4`, cold 491,520-tok prefix, `--effort high`, 4 tasks × 3 seeds = 12 trials, `1.35 GiB` reserve; `645–8,192` gen tokens across the two `k8v4` configs, `532–8,192` across all 4):**
  - `k8v4 + idx_bf16`: cold PP `1,385.22 tok/s`, decode median `54.10 tok/s` (pass-only `53.40`), `6/12` pass, `0` line-repeat triggers, `2` length stops.
  - `k8v4 + idx_fp8_g64`: cold PP `1,384.92 tok/s`, decode median `57.77 tok/s` (pass-only `55.52`), `6/12` pass, `1` line-repeat trigger, `4` length stops.
  - `q8_0 + idx_bf16`: cold PP `1,313.4 tok/s`, decode median `51.42 tok/s`, `4/12` pass, `0` loops, `3` length stops.
  - `q8_0 + idx_fp8_g64`: cold PP `1,289.8 tok/s`, decode median `56.97 tok/s`, `5/12` pass, `1` line-repeat trigger, `4` length stops.
  - **Gate 3 caveats:** Low statistical power (`N=3` seeds on one document seed `20261225`); S1 & S3 had `0/24` full passes across all 4 configs (every `k8v4` pass was S2 & S4 3/3); S3's partial-credit grader in `run_stress_eval.py` does not check duplicate/order errors; excluding `seed=303` reverses the mean-score ordering (`k8v4+idx_bf16 > k8v4+idx_fp8_g64`); and `loop=1` was triggered by line-repetition (`- widgets PR-5023 yes.` ×18), not a strict tail token-period loop.

---

## 3. Summary of Changes

1. **RDNA2 Prefill & Decode Kernel Suite (`1f1d5ab`, `rdna2-opt-20261222`):**
   - `BK=64` zero-spill (`VGPR <= 64`) `sdot4` MoE grouped prefill across all codecs, Fused W1→CompactAct + Compact W2 (`-31%` W2, `-0.77 GiB` scratch), 16K Layer-Major `super_T`, symmetric `r2_mx_shift` rounding, dynamic lossless BF16 WSCALE scan, E8P `neg_bytes` + unified decode dispatch (`RW=4`), and Least-Stale hot-slot cache policy.
2. **Linux HIP Memory & DMTP-5 Fixes (`0cff917`, Phase 2A):**
   - Eliminated Linux HIP pageable RAM overflow (`RSS 25.54–31.72 → 24.06 GiB`, `pageable 0.00 GiB`), prioritized tail hot slots in pinned RAM (`2.00 GiB`), restored `serve` 16K super-batch, and removed RDNA2 DMTP-5 double VRAM hold.
3. **HIP KFD VMM `KvArena ↔ PoolArena` with 1:1 `VmmBank` Pairing (`93c0548`, `7c8a691`, `bd539d2`, `0457007`, `b7472f1`):**
   - **Observed:** On Linux 7.3 / ROCm 7.15 `amdgpu`, Phase 2A logs showed `Warning: Resource leak detected by SharedSignalPool, 820 Signals leaked.` (`790` leaked signals in baseline); `0` warnings were observed across all runs after this change. **Suspected (unconfirmed, no standalone reproducer included in this archive):** corruption when a VMM VA is remapped to a different physical handle (stale TLB / async wipe interaction).
   - **Fix:** `VmmBank` enforces a permanent 1:1 VA↔physical handle invariant across both arenas, monotonic token-activation binding across asymmetric regions (`272/144/132 B`), per-region `KvArena::covers(tokens)` checks, `VmmMapStatus::{Ok, FailedClean, FailedPoisoned}` rollback poisoning, atomic `register_pool()`/`release_pool_handles()` with exclusive `pool_owner_`, checked `hipMemRelease`/`hipMemAddressFree` returns, and active-bank GPU-switch refusal. After this change, `0` `SharedSignalPool` warnings were observed across all runs.
   - **Live 95B regrowth run (`7c8a691`, `results/res_p2c3_vmm_regrow_480k.json`):** `480K → reset → 4097 → 128K → reset → 480K`; full hot-slot sequence including decode steps: `3,817 → 2,878 → 2,871 → 3,817 → 3,793 → 3,560 → 3,553 → 3,817 → 2,878 → 2,871` (cold 480K `1,264.54 PP / 32.37 TG`, final regrown 480K `1,401.13 PP / 51.49 TG`, `0` warnings).
4. **Long-Context Indexer & Asymmetric KV Quantization (`9545026`, `f5be755`, `3853404`, `f4e6bc4`):**
   - Dynamic `pp-pool` borrow for `d_idx_scores` (`128 MiB` ceiling at 512K), RDNA2 multi-row verify indexer, 80-CTA deterministic tile-prefix radix top-K.
   - Split `kv_k_type` / `kv_v_type` (`BF16`, `Q8_0`, `Q4_0`, `FP8_E4M3`), `NcIdxKFp8Tile16` (`132 B/key`, branchless `r2_unpack_e4m3x2_to_h2`), 4×4 asymmetric `k_mqa_attn_mqa16`, unified RDNA2 whole-row prefill `k_mqa_prefill_asym_r2`, and register-only Wave32 FWHT-64/128.

---

## 4. Empirical KV Quantization & Rotation Measurements (16K Single-Run Diagnostic)

16K teacher-forced divergence vs `bf16_p2c` (`>4K` sparse span, `12,288` positions, single run per format). Raw clipped partial KL is in `results/golden_kv/golden_kv_*.json`; both partial KL and renormalized conditional top-64 KL (`cond_top64_kl`) recomputed directly from the `.bin` dumps via `scripts/recompute_cond_kl.py` are in `results/golden_kv/cond_top64_kl_summary.json` (`0` non-finite candidate LSE and `0` non-finite candidate top-64 logits across all rows).

| Format (`KV` / `idx_K` / `rot`) | 512K KV+idxK | >4K Top-1 | >4K Partial KL | >4K Cond-Top64 KL | Commit |
|---|---:|---:|---:|---:|---|
| `bf16` / `fp8_g64` / `0` | 4.641 GiB | 0.8066 | 0.2661 | 0.3168 | `3853404` |
| `q8_0` / `bf16` / `0` | 3.125 GiB | 0.8018 | 0.2645 | 0.3089 | `3853404` |
| `q8_0` / `fp8_g64` / `0` | 2.641 GiB | 0.8031 | 0.2667 | 0.3118 | `3853404` |
| `bf16` / `bf16` / `64` | 5.125 GiB | 0.7954 | 0.2807 | 0.3270 | `f4e6bc4` |
| `fp8` / `fp8_g64` / `64` | 2.641 GiB | 0.7875 | 0.3070 | 0.3554 | `f4e6bc4` |
| `fp8` / `fp8_g64` / `0` | 2.641 GiB | 0.7823 | 0.3133 | 0.3675 | `f4e6bc4` |
| **`k8v4` / `fp8_g64` / `0`** | **2.141 GiB** | **0.7664** | **0.3608** | **0.4284** | `f4e6bc4` |
| **`k8v4` / `bf16` / `0` (launcher default)** | **2.625 GiB** | **0.7683** | **0.3669** | **0.4328** | `7c8a691` |
| `kfp8v4` / `fp8_g64` / `64` | 2.141 GiB | 0.7626 | 0.3736 | 0.4423 | `f4e6bc4` |
| `k8v4` / `fp8_g64` / `64` | 2.141 GiB | 0.7649 | 0.3854 | 0.4443 | `f4e6bc4` |
| `k4v8` / `fp8_g64` / `0` | 2.141 GiB | 0.7397 | 0.4500 | 0.5184 | `f4e6bc4` |
| `q4_0` / `fp8_g64` / `0` | **1.641 GiB** | 0.7288 | 0.4834 | 0.5668 | `f4e6bc4` |

**Observations from this 16K single-run sweep:**
- At equal **`2.141 GiB`** 512K footprint, `k8v4` (`0.4284`) scored lower KL than `kfp8v4+rot64` (`0.4423`) and `k4v8` (`0.5184`). `q4_0` (`1.641 GiB`, `0.5668`) saves another `512 MiB` at higher KL.
- Wave32 FWHT-64 improved 3-bit-mantissa `FP8_E4M3` (`fp8: 0.3675 → 0.3554`, `kfp8v4: 0.4495 → 0.4423`) and slightly reduced `k4v8`/`q4_0` cond-KL (`0.5184 → 0.5141`, `0.5668 → 0.5616`), while slightly worsening linear per-32 `k8v4` (`0.4284 → 0.4443`), so we keep `NCX_KV_ROT=0` for `k8v4`.
- **Personal daily-driver pick (`config/strata-nemochonk-heretic-compact.json`):** `k8v4 + idx_bf16 + rot=0 + NCX_RESERVE_GIB=0.85` gives `4,039` initial hot slots (`+231` vs `3,808` at `1.35 GiB` reserve; projected `~2,894` slots at 480K vs `2,878` measured for `idx_fp8_g64` at `1.35 GiB` — **projected/unmeasured at 480K**, tested live up to `6.7K` tokens in Section 5).

---

## 5. Production Serving Live E2E (`bd539d2`, `results/res_live_e2e.json`)

Executed via `config/start_nemochonk_512k.sh default` (`--ctx 524288 --spec 1 --ram-gib 23 --conversation-cache-mib 4096`, `NCX_ELASTIC_KV=1 NCX_KV_TYPE=k8v4 NCX_IDX_K_TYPE=bf16 NCX_KV_ROT=0 NCX_RESERVE_GIB=0.85`, DMTP-5 ON, CPU Vision ON):

- **Startup:** Ready in `44.02 s` (engine load `40.8 s`), `4,039` initial hot slots (`9.45 GiB` elastic VMM), ready VRAM `15.334 GiB`, steady VRAM after conversation turns `15.438 / 15.984 GiB` (`559 MiB` free), ready RSS `25.76 GiB` (`23.00 GiB` pinned + `1.75 GiB` CPU Vision, `pageable 0.00 GiB`; post-Vision RSS `26.30 GiB`).
- **T1 (`repetition_penalty: 1.1`):** HTTP `400` refused (PASS).
- **T2 (OpenAI `/v1/chat/completions` tool call):** `1.24 s`, valid JSON tool call + reasoning (`16` tokens) (PASS).
- **T3 (Anthropic `/v1/messages` thinking + tool use):** `0.88 s`, `stop_reason: "tool_use"`, `1` thinking block (PASS).
- **T4 (Host-RAM conversation park & restore, `6,669` tokens):** park times `54.2–70.5 ms`, restore **`12.3 ms`** (`65.4 MiB` H2D), `cached_tokens=6669`, decode `54.0–60.8 tok/s` (PASS).
- **T5 (CPU-offloaded Vision query):** `22.39 s`, pre/post VRAM delta `+0.0000 GiB` (`15.438 → 15.438 GiB`; mid-encode transient peak not instrumented), answer accurately extracted all 3 target fields, decode `46.1 tok/s` (PASS).
- **Shutdown:** `rc=0`, `forced_kill=False`, idle VRAM `0.0748 → 0.0748 GiB`, `0` leftover engine PIDs, `0` `SharedSignalPool` warnings.

---

## 6. Objective Verification & Cleanroom (`b7472f1`)

- **Cleanroom (`b7472f1`):**
  - Source scan: `python3 tools/check_no_ggml.py --sources` → `74 files carry provenance wording, 0 problem(s)`
  - Binary scan (`eca29baf...05df`): `python3 tools/check_no_ggml.py build-hip/strata-nemochonk` → `bytes CLEAN; nm CLEAN; no ggml / llama.cpp symbol in 1 of 1 files`
  - Binary scan (`eca29baf...05df`): `python3 tools/check_no_mmq.py build-hip/strata-nemochonk` → `bytes CLEAN; nm CLEAN; no MMQ symbol in 1 of 1 files`
- **GPU `vmmtest` (3× consecutive on `b7472f1`):** `3/3 VMMTEST OK` (`30/30` base rounds + `24/24` asymmetric `272/144/132 B` regrowth steps with `ded_extra=0`, `free VRAM 16192 MiB before == 16192 MiB after`, `0` `SharedSignalPool` warnings; tests normal grow/shrink/regrow paths).
- **CPU fault-injection (mock HIP VMM API; `scripts/run_vmm_fault_inject.sh`, compiled with `-O2 -std=c++17 -Wall -Wextra -DNDEBUG` directly against `b7472f1` `ncx_kvarena.hpp`):** **`11/11 PASS`** — covers P0-2 partial unmap per-region `covers()`, rollback-unmap poisoning, persistent unmap-fail re-init refusal, shared-`VmmBank` partial-release / poison / active-KV-pairing guards, detached-Pool isolation, atomic `register_pool()` refusal & exclusive ownership, `hipMemRelease`/`hipMemAddressFree` failure tracking, GPU-switch refusal, and lifetime VA→PA handle-identity invariant checking.
- **Python unit tests (`b7472f1`):** `pytest` `test_nemochonk_kind.py`, `test_nemochonk_fit.py`, `test_nemochonk_family.py` → **`84 passed in 0.38s`**.

---

## 7. Known Limits & Not Tested

- **Platforms not tested locally:** NVIDIA CUDA, Windows HIP, RDNA3/RDNA4, and Metal builds (only Linux ROCm `7.15.0` on a single RX 6900 XT `gfx1030`).
- **Base divergence:** Currently based on `69332f6` (`v0.2.36.1`), not yet rebased onto latest `Niko1221/Strata@main`.
- **Commit split:** Live HTTP E2E was executed on `bd539d2` and 95B 480K regrowth on `7c8a691` (not re-run on `b7472f1`, which only changed `ncx_kvarena.hpp` VMM ownership/release guards and passed 3× GPU `vmmtest` + 10/10 CPU fault-injection).
- **Numerical parity gaps:**
  - `NCX_R2_IDX_MR=0` vs `1` greedy tokens diverged on `7c8a691` (`16K`: `13/32` exact, first diff at token 11; `270K`: `1/32` exact, first diff at token 1; prefill speed difference also observed but root cause uninstrumented).
  - Direct 16K `>4K` top-1 agreement between `k8v4` portable vs RDNA2 fast prefill kernels is `78.57%` (`0.4221` vs `0.4284` cond-top64 KL against BF16).
  - Full 480K tail teacher-forced KL, `ident --gen 4`, and same-input 480K MR ON/OFF parity have not been run.
- **Serving & tail coverage:**
  - Sampling in `terminal/serve/server.py` applies model-card defaults (`temp=1.0, top_p=1.0, min_p=0.005`) when omitted and rejects numeric `repetition_penalty != 1.0`, rather than forcing client overrides.
  - Max live engine request tested was `499,825` tokens (Gate 3); final `500K..524,288` tail generation, live 480K HTTP conversation-cache parking (`4096 MiB` fits 1 full 480K snapshot arithmetically), full 512K sweep at `NCX_RESERVE_GIB=0.85`, and multi-client cancel/retry endurance were not run live over HTTP.
  - Note on `ncx` HIP logging: some banner paths still print `backend=cuda` under HIP (`P2`).
