#!/usr/bin/env python3
"""Recompute both clipped partial top-64 KL and renormalized conditional top-64 KL
directly from golden_kv .bin dumps (ref bf16_p2c vs every candidate directory)."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path


def read_golden_bin(path: Path):
    data = path.read_bytes()
    n = struct.unpack_from("<i", data, 0)[0]
    off = 4
    rows = []
    for _ in range(n):
        lse = struct.unpack_from("<f", data, off)[0]
        off += 4
        tids = struct.unpack_from("<64i", data, off)
        off += 256
        tvals = struct.unpack_from("<64f", data, off)
        off += 256
        tat = struct.unpack_from("<64f", data, off)
        off += 256
        rows.append((lse, tids, tvals, tat))
    return rows


def eval_pair(ref_rows, cand_rows, start_pos: int = 0) -> dict:
    n = min(len(ref_rows), len(cand_rows))
    partial_kls = []
    cond_kls = []
    top1_eq = 0
    nonfinite_lse = 0
    nonfinite_at_r = 0
    masses = []
    for i in range(start_pos, n):
        r_lse, r_ids, r_vals, _ = ref_rows[i]
        c_lse, c_ids, _, c_at_r = cand_rows[i]
        if not math.isfinite(c_lse):
            nonfinite_lse += 1
            continue
        if any(not math.isfinite(x) for x in c_at_r):
            nonfinite_at_r += 1
            continue
        if r_ids[0] == c_ids[0]:
            top1_eq += 1
        lpr = [r_vals[k] - r_lse for k in range(64)]
        lpc = [c_at_r[k] - c_lse for k in range(64)]
        pr = [math.exp(max(-80.0, x)) for x in lpr]
        qc = [math.exp(max(-80.0, x)) for x in lpc]
        mass_r = sum(pr)
        mass_c = sum(qc)
        masses.append(mass_r)

        pkl = 0.0
        for k in range(64):
            if pr[k] > 1e-12:
                pkl += pr[k] * (lpr[k] - lpc[k])
        partial_kls.append(max(0.0, pkl))

        # Renormalized conditional top-64 KL: D_KL(p_tilde || q_tilde) over teacher top-64 support
        log_mr = math.log(max(mass_r, 1e-30))
        log_mc = math.log(max(mass_c, 1e-30))
        ckl = 0.0
        for k in range(64):
            pt = pr[k] / max(mass_r, 1e-30)
            if pt > 1e-12:
                ckl += pt * ((lpr[k] - log_mr) - (lpc[k] - log_mc))
        cond_kls.append(max(0.0, ckl))

    cnt = max(1, len(partial_kls))
    return {
        "positions": cnt,
        "nonfinite_lse": nonfinite_lse,
        "nonfinite_top64_logits": nonfinite_at_r,
        "top1_match": round(top1_eq / cnt, 5),
        "partial_kl_mean": round(sum(partial_kls) / cnt, 6),
        "cond_top64_kl_mean": round(sum(cond_kls) / cnt, 6),
        "teacher_top64_mass_mean": round(sum(masses) / cnt, 5) if masses else 0.0,
        "teacher_top64_mass_min": round(min(masses), 5) if masses else 0.0,
    }


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("<BENCH_DIR>/golden_kv")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (base / "cond_top64_kl_summary.json")
    ref_bin = base / "bf16_p2c" / "code16k.bin"
    if not ref_bin.is_file():
        raise SystemExit(f"Missing {ref_bin}")
    ref_rows = read_golden_bin(ref_bin)
    results = {}
    for cand_dir in sorted(base.iterdir()):
        if not cand_dir.is_dir() or cand_dir.name in ("bf16", "bf16_idx_fp8", "bf16_p2c"):
            continue
        cbin = cand_dir / "code16k.bin"
        if not cbin.is_file():
            continue
        cand_rows = read_golden_bin(cbin)
        results[cand_dir.name] = {
            "all_16k": eval_pair(ref_rows, cand_rows, 0),
            "sparse_4k_to_16k": eval_pair(ref_rows, cand_rows, 4096),
        }
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for k, v in results.items():
        s = v["sparse_4k_to_16k"]
        print(f"{k:22s} | >4K top1={s['top1_match']:.4f} partial={s['partial_kl_mean']:.4f} cond64={s['cond_top64_kl_mean']:.4f} nf=({s['nonfinite_lse']},{s['nonfinite_top64_logits']})")


if __name__ == "__main__":
    main()
