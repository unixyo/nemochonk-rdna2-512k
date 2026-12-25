# NemoChonk-Nano-95B-A7B 512K Long-Context RDNA2 Optimization & Empirical Verification Report (Final Post-Audit 3)

## 1. System, Artifacts & Provenance
- **Host / GPU:** Ubuntu Linux (`7.3.0-15-generic`), AMD Radeon RX 6900 XT (`gfx1030`, `15.984375 GiB` VRAM), ROCm/HIP `7.15.0`, `60.680 GiB` RAM (`/sys/module/ttm/parameters/pages_limit = 7,953,455` → 76% auto pinned RAM cap `23.058 GiB`), WD_BLACK SN850X NVMe.
- **Repository:** `<REPO_ROOT>`, branch `rdna2-longctx-512k-20261225`, commit range `eddca54..f176f8e`:
  - `eddca54`: Step 1 baseline & hardened 537K stress suite
  - `0cff917`: Phase 2A — eliminate Linux HIP pageable RAM overflow (BF16/Q4 `RSS 31.72 -> 24.06 GiB`; matched Q8 baseline `25.54 -> 24.06 GiB`, `pageable 0.00 GiB`), prioritize tail hot slots in pinned RAM (`2.00 GiB`), restore `serve` 16K Layer-Major super-batch, remove RDNA2 DMTP-5 host double-hold
  - `93c0548`: Phase 2B-1 / 2B-2 — HIP KFD VMM `KvArena` + `PoolArena` with 1:1 `VmmBank` VA↔physical pairing (eliminated Phase 2A `SharedSignalPool, 820 Signals leaked` warning → `0` warnings observed), dynamic `pp-pool` `d_idx_scores` borrow (512K design ceiling `128 MiB`; 480K measured `120 MiB`), RDNA2 `T >= 9` `fdot2_r2` gate
  - `9545026`: Phase 2B-3 — RDNA2 Multi-Row Verify Indexer (`k_dsa_indexer_scores_multirow_r2<MAX_T>`) + 80-CTA deterministic tile-prefix radix Top-K (`launch_topk_det_mt`)
  - `f5be755`: Phase 2C-0 — split `kv_k_type` / `kv_v_type` (`BF16`, `Q8_0`, `Q4_0`, `FP8_E4M3`), `NcIdxKType::{BF16, FP8_G64}` (`NcIdxKFp8Tile16`, 2,112 B / 16 keys = 132 B/key), `kv_rot` (`0|64|128`), `KvArena` 16-row alignment, `ncx_serve.inc` `conv-cache` independent sizing
  - `3853404`: Phase 2C-1 — `FP8_G64 idx_K` append + RDNA2 branchless `r2_unpack_e4m3x2_to_h2` across `fdot2_r2`, `multirow_r2`, `vec`
  - `f4e6bc4`: Phase 2C-2 — `FP8_E4M3` per-32 KV (272 B/row), 4×4 asymmetric `k_mqa_attn_mqa16<K_KV, V_KV>`, unified RDNA2 whole-row prefill `k_mqa_prefill_asym_r2<K_FMT, V_FMT>`, register-only Wave32 orthogonal FWHT-64/128, and host-side `#if defined(STRATA_USE_HIP)` fix activating `launch_dsa_indexer_scores_multirow_r2_impl`
  - **`7c8a691`**: Phase 2C-3 (Audit-1 P0/P1 remediation) — fix P0-1 HIP FP8 `nc_dsa_indexer_topk` fallback double-launch, fix P1-2/P1-3/P2-10 `VmmBank`/`KvArena`/`PoolArena` (highest-index tail binding, monotonic token-activation ordering, exact paired+unpaired `pool_trim_needed`, bidirectional `kv_is_mapped` exclusion, checked `hipMemUnmap`), and extend `vmmtest` with asymmetric regrowth checks.
  - `bd539d2`: Phase 2C-4 (Audit-2 P0-2 & P1-4 remediation) — add per-region `KvArena::covers(tokens)` to `Engine::ensure_kv_for()` (preventing total-byte masking after partial unmap failure), propagate `KvArena::shrink()` / `PoolArena::trim_to()` `bool` status, distinguish `VmmMapStatus::{Ok, FailedClean, FailedPoisoned}` so rollback-unmap failure permanently poisons the handle/region, and guard `KvArena`/`PoolArena`/`VmmBank` `release_all()` + `PoolArena::init()` against freeing still-mapped/poisoned VAs or handles.
  - `0457007`: Phase 2C-5 (Audit-3 P1-4 closure) — `VmmBank::release_pool_handles()` returns `bool` and preserves mapped/KV-paired/poisoned handles; `register_pool()` blocks overwrite; `KvArena::release_all()` unbinds released regions; `PoolArena::init()` checks `has_kv_refs()` / `has_held_pool_handles()`.
  - **`f176f8e` (`HEAD`)**: Phase 2C-6 (Audit-4 P1-4a..d closure) — exclusive `pool_owner_` token + atomic 2-phase `register_pool()`/`release_pool_handles()` (never releases unmapped tail handles while a `PoolArena` owns its VA), clear `bank_ = nullptr` on clean detach (`PoolArena`/`KvArena`), check `hipMemRelease` & `hipMemAddressFree` return codes, block GPU device switch on active shared `VmmBank`, and require `!regions_.empty()` in `KvArena::covers()`.
- **Binary Checksums (per milestone; older JSONs do not embed binary SHA-256):**
  - **Current production binary (`f176f8e`):** `<REPO_ROOT>/build-hip/strata-nemochonk` == `<BENCH_DIR>/strata-nemochonk-p2c6` (`SHA-256: e98beb160e39d4435ffd032cea11222c5f88bc45a903c35097d3cc1ab1c4c04d`). Verified on `f176f8e`: GPU `vmmtest` 3× (`3/3 VMMTEST OK`, `ded_extra=0`, `16192 MiB` before == after), binary Cleanroom (`check_no_ggml.py`, `check_no_mmq.py`: `bytes CLEAN; nm CLEAN`); separately on `f176f8e` source: `check_no_ggml.py --sources` (`0 problem(s)`), CPU mock fault-injection (`run_vmm_fault_inject.sh`, `-DNDEBUG`: `10/10 PASS` including VA→PA lifetime invariant and `P1-4a..d`), and Python `pytest` (`84 passed in 0.42s`).
  - **Phase 2C-4 snapshot (`bd539d2`):** `<BENCH_DIR>/strata-nemochonk-p2c4` (`11,524,608 bytes`, `SHA-256: 3ba9b8ec38766728a10d7e1dcfd7be44f742f80aac5bdff6a867d9d577c1a91a`). Used for Section 5 Live E2E (`res_live_e2e.json`) and Audit-3 verification.
  - **Phase 2C-3 snapshot (`7c8a691`):** `<BENCH_DIR>/strata-nemochonk-p2c3` (`SHA-256: fa7c3d11413bab0dcc169d309ba8f45a83ce5abd27528e25df30f306c51ecd3a`). Used for `p2c3_k8v4_idxbf16` Gate 1, P0-1 16K/270K `MR=0/1`, and live 95B `480K→reset→4097→128K→reset→480K` regrowth run.
  - **Phase 2C-2 snapshot (`f4e6bc4`):** `<BENCH_DIR>/strata-nemochonk-p2c2` (`SHA-256: 3beaa58259a6d555ffcd0523b5eda4fab4c547b2f357e3996539aba865f7486f`). Used for Phase 2C-2 Gate 1/2/3 and `res_speed_p2c_*` runs. Earlier Step 1 / Phase 2A / Phase 2B speed JSONs were captured on their respective milestone builds (`strata-nemochonk-p2a`, `-p2b2`, `-p2b3`).
- **Model Pack & Companions (`<MODEL_DIR>/`):**
  - Base: `Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata` (`35.533 GiB`)
  - Drafter: `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.00 GiB`; `0.354 GiB` VRAM)
  - Vision: `NemoChonk-Nano-95B-A7B-Vision.strata` (`--vision-mode cpu`, `0.00 GiB` steady VRAM delta, `1.75 GiB` RAM)

---

## 2. Full 512K Speed, VRAM, Expert Hit Rate & Reset Curves (`step1_bench.py speed`, `--ctx 524288 --elastic 1 --dmtp5`, `temp=1.0, top_p=1.0, min_p=0.005`, `--gen 64`)

> **Important Note on `--spec 1` vs `--spec 2` (Audit P1-1):** In `ncx_main.cu` / `ncx_serve.inc`, `g_serve_spec` is treated as Boolean (`0` = OFF, nonzero = ON). Therefore `res_speed_p2c_512k_k8v4_idxfp8_spec1.json` and `..._spec2.json` are **repeat measurements of the identical engine path**, NOT a different speculative depth. Both runs are reported below to show run-to-run variance.

| Config & Raw JSON | 512K KV+idxK | RSS (GiB) | 4K PP / TG (hit) | 32K PP / TG (hit) | 128K PP / TG (hit) | 256K PP / TG (hit) | 480K (491K) PP / TG (hit) | Reset TG (VRAM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 1 Baseline `512K Q8_0 el=1 --spec 1` (`res_speed_512k_q8_el1_dmtp.json`) | 3.125 GiB | 25.54 | 1723.2 / 29.6 (0.689) | 1499.9 / 42.6 (0.682) | 1392.0 / 38.0 (0.679) | 771.3 / 37.1 (0.712) | **336.2 / 28.2** (0.670) | 42.1 (11.91G) |
| Phase 2B-2 `512K Q8_0 el=1 --spec 1` (`res_speed_p2b_512k_q8_el1_dmtp.json`) | 3.125 GiB | 24.07 | 907.5† / 45.4 (0.792) | 1575.5 / 44.1 (0.787) | 1610.2 / 35.9 (0.799) | 1038.1 / 31.7 (0.782) | 1195.6 / 27.1 (0.674) | 45.8 (14.94G) |
| Phase 2B-3 `512K Q8_0 el=1 --spec 1` (`res_speed_p2b3_512k_q8_spec1.json`) | 3.125 GiB | 24.07 | 1750.5 / 38.4 (0.792) | 942.2† / 41.3 (0.779) | 1421.1 / 37.8 (0.801) | 717.8 / 38.3 (0.749) | 933.3 / 28.8 (0.673) | 40.7 (14.94G) |
| Phase 2C-2 `k8v4 + idx_bf16 --spec 1` (`res_speed_p2c_512k_k8v4_idxbf16_spec1.json`) | 2.625 GiB | 23.49 | 1705.8 / 53.6 (0.804) | 887.7† / 50.2 (0.806) | 1642.2 / 45.5 (0.797) | 1434.8 / 47.4 (0.736) | 1197.7 / 36.3 (0.667) | 38.0 (14.94G) |
| Phase 2C-2 `k8v4 + idx_fp8_g64` Run 1 (`res_speed_p2c_512k_k8v4_idxfp8_spec1.json`) | **2.141 GiB** | 24.07 | 1768.5 / 54.5 (0.812) | 1758.7 / 57.2 (0.811) | 1580.9 / 40.5 (0.792) | 1439.6 / 42.5 (0.727) | 1084.6 / 35.7 (0.690) | 33.6 (14.94G) |
| Phase 2C-2 `k8v4 + idx_fp8_g64` Run 2 (`res_speed_p2c_512k_k8v4_idxfp8_spec2.json`) | **2.141 GiB** | 24.07 | 1797.2 / 56.1 (0.814) | 1762.2 / 53.5 (0.803) | 1640.9 / 48.8 (0.803) | 1439.2 / 48.9 (0.794) | **1197.6 / 39.2** (0.719) | 37.9 (14.94G) |

- (`†` Observed single-point prefill dip outliers; root cause uninstrumented at OS page-fault/I/O level.)
- **Matched-Harness 480K Speedups (Same `step1_bench.py` 262K→491K 229,376-token increment, same `--gen 64`):**
  - `k8v4 + idx_fp8_g64` Run 1 / Run 2 vs Step 1 Baseline: **`3.23×–3.56×` PP**, **`1.27×–1.39×` TG** (`k8v4 + idx_bf16`: **`3.56×` PP**, **`1.29×` TG**).
  - **Root physical work reduction (same 229,376-token increment):**
    - `k8v4 + idx_bf16`: PCIe expert slab uploads dropped **`1,178.68 -> 446.81 GiB` (`-62.09%`)**, expert copies `554,345 -> 211,599` (`-61.83%`), time `682.21s -> 191.52s`.
    - `k8v4 + idx_fp8_g64`: PCIe expert slab uploads dropped **`1,178.68 -> 439.12 GiB` (`-62.74%`)**, expert copies `554,345 -> 208,063` (`-62.47%`), time `682.21s -> 191.53–211.48s`.
  - **Cumulative incremental prefill to 491,520 tokens:** `944.25s` (baseline) → `377.43s` (`k8v4+idx_bf16`, `2.50×`) / `361.06–383.33s` (`k8v4+idx_fp8_g64`, `2.46×–2.62×`).
  - **491K hot slots gained vs Q8+BF16:** `2,878 - 2,447 = +431` slots (`+215` vs `k8v4+idx_bf16`'s `2,663`).
  - **Separate long-generation observation (Gate 3, cold 491,520-tok prefix, `--effort high`, 645–8,192 gen tokens — NOT directly divided by Step 1 incremental/64-tok baseline):** cold PP `1,384.9 tok/s` (`k8v4+idx_fp8_g64`) / `1,385.2 tok/s` (`k8v4+idx_bf16`); sustained decode median `57.77 tok/s` (pass-only `55.52`) / `54.10 tok/s` (pass-only `53.40`).

---

## 3. Empirical Quality Tournament (Gates 1, 2, 3)

### 3.1 Gate 1 — 16K Teacher-Forced Logit Divergence vs `bf16_p2c` Reference (`<BENCH_DIR>/golden_kv/golden_kv_p2c*.json`)

> **KL Metric Clarification (Audit P1-5 & P1-6):** `golden_kv_check.py`'s `kl_mean` computes clipped teacher-top64 partial KL $\max(0, \sum_{i\in T_{64}} p_i \log(p_i/q_i))$ (unnormalized over $T_{64}$; teacher top-64 mass mean `0.8475`, min `0.1057`). Both the harness's `partial KL` and the **renormalized conditional top-64 KL (`cond_top64_kl`)** recomputed directly from `.bin` dumps are listed below. Also note that similar KL against a common BF16 reference does **not** imply token-level parity between two candidates: direct >4K top-1 agreement is `80.82%` (`Q8+idx_bf16` vs `Q8+idx_fp8_g64`), `78.77%` (`K8V4+idx_bf16` vs `K8V4+idx_fp8_g64`), and `78.57%` (`K8V4 portable` vs `K8V4 RDNA2 fast`).

| Format Key | KV | `idx_K` | `kv_rot` | All 16K Top-1 | All Partial KL | All Cond-Top64 KL | >4K Top-1 | >4K Partial KL | >4K Cond-Top64 KL | Non-finite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p2c1_bf16_idxfp8` | `bf16` | `fp8_g64` | 0 | 0.8380 | 0.2193 | 0.2601 | 0.8066 | 0.2661 | 0.3168 | 0 |
| `p2c1_q8_idxbf16` | `q8_0` | `bf16` | 0 | 0.8196 | 0.2393 | 0.2766 | 0.8018 | 0.2645 | 0.3089 | 0 |
| `p2c1_q8_idxfp8` | `q8_0` | `fp8_g64` | 0 | 0.8204 | 0.2399 | 0.2778 | 0.8031 | 0.2667 | 0.3118 | 0 |
| `p2c2_bf16_rot64` | `bf16` | `bf16` | 64 | 0.8146 | 0.2482 | 0.2873 | 0.7954 | 0.2807 | 0.3270 | 0 |
| `p2c2_fp8_r0` | `fp8` | `fp8_g64` | 0 | 0.8028 | 0.2829 | 0.3281 | 0.7823 | 0.3133 | 0.3675 | 0 |
| `p2c2_fp8_r64` | `fp8` | `fp8_g64` | 64 | 0.8072 | 0.2745 | 0.3141 | 0.7875 | 0.3070 | 0.3554 | 0 |
| `p2c2_k8v4_port` (portable) | `k8v4` | `fp8_g64` | 0 | 0.7938 | 0.3172 | 0.3720 | 0.7713 | 0.3572 | 0.4221 | 0 |
| **`p2c2_k8v4_r0` (RDNA2 fast)** | **`k8v4`** | **`fp8_g64`** | **0** | **0.7896** | **0.3196** | **0.3757** | **0.7664** | **0.3608** | **0.4284** | **0** |
| **`p2c3_k8v4_idxbf16`** | **`k8v4`** | **`bf16`** | **0** | **0.7913** | **0.3246** | **0.3792** | **0.7683** | **0.3669** | **0.4328** | **0** |
| `p2c2_k8v4_r64` | `k8v4` | `fp8_g64` | 64 | 0.7879 | 0.3421 | 0.3908 | 0.7649 | 0.3854 | 0.4443 | 0 |
| `p2c2_kfp8v4_r64` | `kfp8v4` | `fp8_g64` | 64 | 0.7865 | 0.3342 | 0.3907 | 0.7626 | 0.3736 | 0.4423 | 0 |
| `p2c2_kfp8v4_r0` | `kfp8v4` | `fp8_g64` | 0 | 0.7850 | 0.3442 | 0.3971 | 0.7625 | 0.3838 | 0.4495 | 0 |
| `p2c2_k4v8_r0` | `k4v8` | `fp8_g64` | 0 | 0.7631 | 0.4001 | 0.4576 | 0.7397 | 0.4500 | 0.5184 | 0 |
| `p2c2_k4v8_r64` | `k4v8` | `fp8_g64` | 64 | 0.7634 | 0.4016 | 0.4523 | 0.7415 | 0.4536 | 0.5141 | 0 |
| `p2c2_q4_r0` | `q4_0` | `fp8_g64` | 0 | 0.7532 | 0.4328 | 0.5020 | 0.7288 | 0.4834 | 0.5668 | 0 |
| `p2c2_q4_r64` | `q4_0` | `fp8_g64` | 64 | 0.7496 | 0.4436 | 0.5013 | 0.7266 | 0.4937 | 0.5616 | 0 |

Supported Gate 1 conclusions (preserved under both partial and conditional top-64 KL):
- At the same `2.14 GiB` 512K footprint, `k8v4` (`0.4284`) clearly beats `k4v8` (`0.5184`) and `kfp8v4+rot64` (`0.4423`).
- FWHT-64 helps 3-bit-mantissa `FP8_E4M3` (`fp8: 0.3675 -> 0.3554`, `kfp8v4: 0.4495 -> 0.4423`), but worsens linear per-32 `k8v4` (`0.4284 -> 0.4443`), confirming `NCX_KV_ROT=0` for `k8v4`.
- `K8V4 + idx_fp8_g64` (`0.4284`) and `K8V4 + idx_bf16` (`0.4328`) sit at nearly identical distance from BF16 at 16K.

### 3.2 Gate 2 — 256K Hardened Stress (`--effort low`, 4 tasks × 5 seeds = 20 trials, `temp=1.0, top_p=1.0, min_p=0.005`)

| Config & Raw JSON | Pass | Mean Score | S1 | S2 | S3* | S4 | 256K Cold PP | TG med (p90) | len | unth | loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q8_0 + idx_fp8_g64` (`res_stress_g2_256k_q8_idxfp8.json`) | 10/20 | 0.5500 | 0.200 | 1.000 | 0.000 | 1.000 | 1444.3 | 60.24 (64.41) | 7 | 6 | 0 |
| `k8v4 + idx_fp8_g64` (`res_stress_g2_256k_k8v4_idxfp8.json`) | 9/20 | 0.5314 | 0.286 | 1.000 | 0.000 | 0.840 | 1579.5 | 61.00 (67.29) | 5 | 5 | 0 |
| `q4_0 + idx_fp8_g64` (`res_stress_g2_256k_q4_idxfp8.json`) | 9/20 | 0.5100 | 0.200 | 1.000 | 0.000 | 0.840 | 1576.6 | 60.59 (66.26) | 6 | 6 | 0 |
| `kfp8v4 + idx_fp8_g64 + rot64` (`res_stress_g2_256k_kfp8v4_r64.json`) | 8/20 | 0.4660 | 0.057 | 0.967 | 0.000 | 0.840 | 1251.0 | 59.36 (65.66) | 8 | 8 | 0 |

(`*` All 20/20 `S3_telemetry` trials hit the 2048-token `low` effort limit mid-`[THINK]`, so S3 did not discriminate formats in Gate 2.)

### 3.3 Gate 3 — Complete 2×2 480K (`491,520` tokens) Finals (`--effort high`, 4 tasks × 3 seeds = 12 trials, `temp=1.0, top_p=1.0, min_p=0.005`)

| Config & Raw JSON | 512K KV+idxK | Pass | Mean Score | S1 | S2 | S3 | S4 | 491K Cold PP | TG med (pass-only) | len | unth | loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k8v4 + idx_fp8_g64` (`res_stress_g3_480k_k8v4_idxfp8.json`) | **2.141 GiB** | 6/12 | 0.6310 | 0.238 | 1.000 | 0.286 | 1.000 | 1384.9 | 57.77 (55.52) | 4 | 3 | 1 |
| `k8v4 + idx_bf16` (`res_stress_g3_480k_k8v4_idxbf16.json`) | 2.625 GiB | 6/12 | 0.6131 | 0.286 | 1.000 | 0.167 | 1.000 | 1385.2 | 54.10 (53.40) | 2 | 2 | 0 |
| `q8_0 + idx_bf16` (`res_stress_g3_480k_q8_idxbf16.json`) | 3.125 GiB | 4/12 | 0.5905 | 0.429 | 1.000 | 0.000 | 0.933 | 1313.4 | 51.42 (—) | 3 | 3 | 0 |
| `q8_0 + idx_fp8_g64` (`res_stress_g3_480k_q8_idxfp8.json`) | 2.641 GiB | 5/12 | 0.5456 | 0.238 | 0.944 | 0.000 | 1.000 | 1289.8 | 56.97 (—) | 4 | 4 | 1 |

**Statistical & Grading Limitations (Transparent Disclosure per Audit-1):**
- **Low statistical power (`N=3` seeds on one document seed `20261225`):** Across all 4 configs, S1 & S3 had `0/24` full passes; both `k8v4` configs passed the exact same `6/12` trials (all 3 seeds of S2 & S4). Excluding `seed=303` reverses the mean score order (`k8v4+idx_bf16 0.5893 > k8v4+idx_fp8_g64 0.5714`).
- **S3 partial-credit grader flaw (`run_stress_eval.py` P2-1):** `k8v4+idx_fp8_g64` `seed=303` scored `0.8571` despite omitting `PR-3681`, duplicating `PR-5023`, and giving `P99_SUM=53826` (truth `58633`).
- **`loop=1` detail:** Both `idx_fp8_g64` runs triggered the line-repetition detector on S3 `seed=101` (`- widgets PR-5023 yes.` ×18 and `[PROFILE_ROW]` ×8; neither was a strict tail token-period loop, though both hit the 8192-token limit unclosed). In the `12`-trial sample, both `idx_bf16` configs observed `0` loop detections and `k8v4+idx_bf16` had fewer length stops (`2 vs 4`).
- **Practical format selection:**
  - `k8v4 + idx_fp8_g64`: `-496 MiB` KV cache (`+215` hot slots at 491K), `+4.0%` pass-only TG (`55.52 vs 53.40`) / `+6.8%` overall TG (`57.77 vs 54.10`), same cold PP (`1385 tok/s`).
  - `k8v4 + idx_bf16`: 1-line env switch (`NCX_IDX_K_TYPE=bf16`), observed `0` loop / `2` length stops in the 12-trial 480K sample and `S1=0.286 vs 0.238`, recommended by Audit-1 as the stability-first baseline.

---

## 4. Production Serving Setup (`terminal/serve`)
- **Config:** `<MODEL_DIR>/strata-nemochonk-heretic-compact.json` (previous 131K config backed up at `.bak_pre_512k`)
- **Launcher:** `<MODEL_DIR>/start_nemochonk_512k.sh` (port `8095` default to avoid existing `<local-service-on-18082>` proxy on `18082`; uses dedicated venv `<VENV_DIR>/bin/python` stored on `<COLD_DATA>`; supports modes `default`, `fp8`, `ram20`, `stop`)
- **Desktop Shortcut:** `<DESKTOP_SHORTCUT>` (`desktop-file-validate` passed; double-click runs `default` in Konsole; right-click actions for `Fp8Idx`, `Ram20`, `Stop`)
- **Key settings (Final User-Selected Production Defaults):**
  - `--ctx 524288`, `--spec 1`, `--ram-gib 23` (locked in `user_args` so `nemochonk_kind.memory_args()` cannot overwrite above Linux TTM 76% cap `23.06 GiB`), `--conversation-cache-mib 4096`
  - **Conversation cache capacity caveat (Audit P1-9):** At `5,376 B/tok` (`k8v4+idx_bf16`, default) or `4,384 B/tok` (`k8v4+idx_fp8_g64`, `fp8` mode), one 491,520-token DSA snapshot takes `~2,520 MiB` (`idx_bf16`) / `~2,055 MiB` (`idx_fp8_g64`) plus GDP checkpoints (`~2.90 GiB` / `~2.44 GiB` conservative total); by capacity arithmetic `4096 MiB` fits **1** full 480K snapshot (not 2 simultaneous 480K chats), though live 480K HTTP parking itself has not been executed.
  - `nemochonk_dmtp5` enabled (`0.354 GiB` VRAM), `nemochonk_vision` enabled with `nemochonk_vision_device: "cpu"` (`0.00 GiB` steady VRAM delta, `1.75 GiB` RAM)
  - `env`: `HIP_VISIBLE_DEVICES=0`, `NCX_ELASTIC_KV=1`, `NCX_KV_TYPE=k8v4`, **`NCX_IDX_K_TYPE=bf16`** (stability-first default; `fp8` mode overrides to `fp8_g64`), `NCX_KV_ROT=0`, **`NCX_RESERVE_GIB=0.85`** (+ `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0` auto-added by `hip_graph_env`)
  - **VRAM headroom tuning:** Reducing reserve from default `1.35 GiB` to `0.85 GiB` raised initial hot slots from `3,808` to **`4,039`** (`+231` slots; projected `~2,894` slots at 480K vs `2,878` measured for `idx_fp8_g64` at `1.35 GiB` reserve — projection unmeasured at 480K; tested live up to `6.7K` tokens in Section 5) with steady VRAM **`15.438 / 15.984 GiB`** (**`559 MiB` free** alongside `<desktop-overlay-process>`'s `60.25 MiB` on discrete RX 6900 XT).
  - **Sampling behavior (Audit P1-8):** `terminal/serve/server.py` applies the model card defaults (`temperature=1.0, top_p=1.0, min_p=0.005`) whenever a request or shared chat settings do not override them, and rejects numeric `repetition_penalty != 1.0` with HTTP 400 (`1.0` is accepted as no-op).

---

## 5. Live Production E2E Verification on `bd539d2` Final Config (`<BENCH_DIR>/res_live_e2e.json`)
Executed directly via `start_nemochonk_512k.sh default` (`k8v4 + idx_bf16 + rot=0 + NCX_RESERVE_GIB=0.85`) on `http://127.0.0.1:8095` with `run_live_e2e.py` (matched `strata-nemochonk --serve` PID RSS, highest-VRAM dGPU selector, `cached_tokens` + `conv-cache: restored` assertion, 3-element visual extraction assertion, clean return-code & non-forced-kill check with non-zero exit propagation on any failure):

- **Startup:** Ready in **`44.02s`** (`pid=<PID>`, **`4,039` hot slots / `9.45 GiB` elastic VMM pool**, ready VRAM `15.334 GiB`, steady VRAM **`15.438 / 15.984 GiB` (`559 MiB` free)**, matched `strata-nemochonk --serve` **`RSS = 25.76 GiB`** = `23.00 GiB pinned + 1.75 GiB CPU vision + ~1.0 GiB runtime`, `pageable = 0.00 GiB`).
- **T1 (`repetition_penalty: 1.1`):** **PASS** (HTTP `400`).
- **T2 (OpenAI `/v1/chat/completions` Tool Call + Default Sampling):** **PASS** (`1.24s`, `read_file({"path":"/etc/hostname","start_line":1})`, `reasoning_tokens=16`).
- **T3 (Anthropic `/v1/messages` Thinking + Tool Use):** **PASS** (`0.88s`, `stop_reason: "tool_use"`, `thinking_blocks: 1`, `get_gpu_temp({"device_index": 0})`).
- **T4 (Host-RAM Conversation Park & Restore, 6,669 tokens, `6669 % 16 = 13`):** **PASS** (`a1=6.30s`, `b1=4.31s`, `a2=1.44s`, **`cached_tokens = 6669`, `restore_logged = True`, `restored 6669 tokens (65.4 MiB H2D) in 12.3 ms`**, decode `54.0–60.8 tok/s` with DMTP-5).
- **T5 (CPU-Offloaded Vision Query on `<SAMPLE_SCREENSHOT_JPG>`):** **PASS** (`22.39s`, **`vram_delta = +0.0000 GiB`** (`15.438 -> 15.438 GiB`), matched all 3 required facts: `Google Colab`, `Untitled2.ipynb`, `38.6 / 95.6 GB`, decode `46.1 tok/s`).
- **Shutdown:** **`rc=0, forced_kill=False`**, `vram_after = 0.0748 GiB` (matches pre-test `0.0748 GiB`), `leftover = []`, `SharedSignalPool` warnings `0`.
- **Scope Not Yet Tested Live over HTTP:** 480K-scale HTTP conversation switching, generation in the final `500K..524,288` tail band (max verified engine request was `499,825` tokens in Gate 3), instantaneous peak VRAM mid-CPU-vision encode, full 512K speed sweep at `NCX_RESERVE_GIB=0.85` (4,039 slots; Section 2 table was measured at default `1.35 GiB` reserve / 3,808–3,817 slots), and long-running multi-client cancel/retry endurance.

---

## 6. Phase 2C-3 (`7c8a691`) & Phase 2C-4 (`bd539d2`) Audit Remediation Verification
1. **P0-1 (`nc_kernels.cu:3454-3474` HIP FP8 Fallback Double-Launch Fixed):**
   - `objdump -dC build-hip/strata-nemochonk` confirms `k_dsa_indexer_scores_vec<true>` jumps directly to the single shared `hipLaunchKernel@plt`, mutually exclusive with `k_dsa_indexer_scores_vec<false>`.
   - Live 95B `NCX_R2_IDX_MR=0` (FP8 vec fallback) vs `MR=1` (`res_p2c3_p01_parity.json`, `log_p2c3_p01_*.txt`): completed with **no observed fault** at both `16,384` tokens (`exact_match=13/32, first_diff=11`, `pp=1371.8 vs 1791.2`) and `270,336` tokens (past the old `262,144` OOB cliff: `mr_off pp=868.2 / tg=36.3`, `mr_on pp=1566.3 / tg=39.1`; greedy diverged at token 1; note per Audit-2 P1-6/P1-10: root cause of both the token-1 divergence and the unexplained prefill speed gap between MR=0 and MR=1 on aligned chunks has not been instrumented at per-layer score/clock level, so the PP delta is recorded only as an individual run observation, not claimed as an MR prefill speedup).
2. **P0-2 & P1-2 / P1-3 / P1-4 / P2-10 (`ncx_kvarena.hpp`, `ncx_main.cu` — VMM Safety, Regrowth & Fault-Injection Proofs):**
   - **CPU Fault-Injection Tests on Actual `ncx_kvarena.hpp` (`<BENCH_DIR>/test_vmm_fault_inject.cpp`):**
     - **Test 1 (Audit-2 P0-2 exact scenario: `4096 → 491520 → reset [1st K unmap fails] → 16384`):** `shrink(4096)` returns `false`, `PoolArena::grow_to` has `0` double-maps, `mapped_bytes() = 190 MiB > bytes_for(16384) = 128 MiB` yet `kv.covers(16384) == false`, triggering trim+ensure until all 24/24 regions satisfy `covers(16384) == true` (`0` bad-frees).
     - **Test 2 (Audit-2 P1-4 ① rollback unmap failure):** `hipMemSetAccess` failure + rollback `hipMemUnmap` failure returns `VmmMapStatus::FailedPoisoned`, permanently poisoning both handle and region (`0` double-maps, `0` bad-frees on `release_all()`).
     - **Test 3 (Audit-2 P1-4 ② PoolArena persistent unmap failure):** `trim_to()` returns `ok=false`, `release_all()` skips freeing still-mapped VA/handles, persistent unmap failure causes `PoolArena::init()` to refuse re-init (`false`), and clean recovery after unmap succeeds leaks `0` handles (`0` bad-frees).
     - **Tests 4–10 (`0457007` & `f176f8e`, `run_vmm_fault_inject.sh`, `-DNDEBUG`, VA→PA lifetime invariant + `hipMemRelease`/`hipMemAddressFree` fault checks):** Verified all 3 Audit-3 P1-4 shared-`VmmBank` repros plus Audit-4 `P1-4a..d` (detached Pool A re-release/dtor isolation, atomic `register_pool()` refusal & exclusive Pool ownership even when fully trimmed, `hipMemAddressFree`/`hipMemRelease` error tracking, active shared-bank GPU-switch refusal, and empty `KvArena::covers() == false`).
   - **3× GPU `vmmtest` on `f176f8e` (and `bd539d2` / `0457007`)** (30 base rounds + asymmetric `272/144/132 B` regression scenarios):
     - `asym_480k_reset_4097`: `480K (trim 2048 MiB) -> reset -> 4097 (trim 48 MiB, pool 3024 MiB) -> 128K (trim 496 MiB) -> reset -> 480K (2048 MiB) -> reset -> 512K (2128 MiB)`, **`ded_extra=0` on every step**.
     - `asym_128k_256k_480k`: `128K (544 MiB) -> reset -> 256K (1104 MiB) -> reset -> 480K (2048 MiB)`, **`ded_extra=0` on every step**.
     - Free VRAM `16192 MiB before == 16192 MiB after` across all 3 runs, `0` errors, `0` `SharedSignalPool` warnings.
   - **Live 95B `480K → reset → 4097 → 128K → reset → 480K` (`res_p2c3_vmm_regrow_480k.json`, `log_p2c3_vmm_regrow_480k.txt`, captured on `7c8a691`):**
     - `1_cold_480k`: hot slots `3817 -> 2878` (`-2.002 GiB`), `pp=1264.54, tg=32.37, vram=14.9408G` (`ncx_engine` log `device used 14.62 GiB`)
     - `reset -> 2_after_reset_4097`: restored `3817` (`re-seed 946`), shrunk only **`3817 -> 3793` (`-0.049 GiB`)**, `pp=1609.82, tg=36.87, vram=14.9408G` (`device used 14.74 GiB`)
     - `3_extend_128k`: shrunk **`3793 -> 3560` (`-0.484 GiB`)**, `pp=1710.94, tg=59.68, vram=14.9409G` (`device used 14.74 GiB`)
     - `reset -> 4_after_reset_480k`: restored `3817` (`re-seed 264`), shrunk exact **`3817 -> 2878` (`-2.002 GiB`)**, `pp=1401.13, tg=51.49, vram=14.9409G` (`device used 14.74 GiB`; rounded VRAM readings differed by `<= 0.0001 GiB` across the 4 points, `0` `SharedSignalPool` warnings).
3. **Unit Tests:** `pytest` `terminal/serve/test_nemochonk_kind.py`, `test_nemochonk_fit.py`, `test_nemochonk_family.py`: **84 passed in 0.38s**.

---
