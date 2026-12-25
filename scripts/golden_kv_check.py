#!/usr/bin/env python3
"""Secondary diagnostic: teacher-forced top-64 KL divergence & top-1 agreement of KV formats vs BF16."""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

from step1_bench import (EXE, KV_ALIASES, KV_AXIS_ENV, KV_NAMES, add_kv_axis_args, effective_kv_config,
                         requested_kv_config, set_kv_env)

MODEL = Path("<MODEL_DIR>/Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata")
BENCH_DIR = Path("<BENCH_DIR>")
OUT_DIR = BENCH_DIR / "golden_kv"


def read_golden_bin(path: Path):
    data = path.read_bytes()
    n = struct.unpack_from("<i", data, 0)[0]
    off = 4
    rows = []
    # per position: f32 lse, 64*i32 tids, 64*f32 tvals, 64*f32 tat
    rec_sz = 4 + 64 * 4 * 3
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


def write_teacher_tids(ref_rows, ids: list[int], out_path: Path):
    buf = bytearray()
    buf += struct.pack("<i", len(ids))
    buf += struct.pack(f"<{len(ids)}i", *ids)
    for _, tids, _, _ in ref_rows:
        buf += struct.pack("<64i", *tids)
    out_path.write_bytes(buf)


def compare_vs_ref(ref_rows, cand_rows, start_pos: int = 0) -> dict:
    n = min(len(ref_rows), len(cand_rows))
    kls = []
    top1_eq = 0
    top5_eq = 0
    nonfinite = 0
    for i in range(start_pos, n):
        r_lse, r_ids, r_vals, _ = ref_rows[i]
        c_lse, c_ids, _, c_at_r = cand_rows[i]
        if not math.isfinite(c_lse):
            nonfinite += 1
            continue
        if r_ids[0] == c_ids[0]:
            top1_eq += 1
        if r_ids[0] in c_ids[:5]:
            top5_eq += 1
        # Approx KL(P_ref || P_cand) over teacher top-64 mass (renormalized on top-64)
        kl = 0.0
        mass = 0.0
        for k in range(64):
            lp_r = r_vals[k] - r_lse
            lp_c = c_at_r[k] - c_lse
            p_r = math.exp(max(-80.0, lp_r))
            mass += p_r
            if p_r > 1e-12:
                kl += p_r * (lp_r - lp_c)
        kls.append(max(0.0, kl))
    cnt = max(1, len(kls))
    kls_s = sorted(kls)
    return {
        "positions": cnt,
        "nonfinite": nonfinite,
        "top1_match": round(top1_eq / cnt, 5),
        "top5_hit": round(top5_eq / cnt, 5),
        "kl_mean": round(sum(kls) / cnt, 6),
        "kl_p95": round(kls_s[int(0.95 * (cnt - 1))], 6),
        "kl_p99": round(kls_s[int(0.99 * (cnt - 1))], 6),
        "kl_max": round(kls_s[-1], 6),
    }


def run_golden(kv: str, args: argparse.Namespace, prompts: Path, out_dir: Path, teacher_dir: Path | None) -> None:
    """One `strata-nemochonk golden` run; fails unless the engine's log confirms the KV format."""
    env = os.environ.copy()
    set_kv_env(env, kv, args)
    env["NCX_ELASTIC_KV"] = "1"
    cmd = [str(EXE), "golden", "--model", str(MODEL), "--ctx", str(args.ctx), "--prompts", str(prompts), "--out", str(out_dir)]
    if teacher_dir is not None:
        cmd += ["--teacher-dir", str(teacher_dir)]
    log = []
    with subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, text=True) as proc:
        for line in proc.stderr:
            sys.stderr.write(line)
            log.append(line.rstrip("\n"))
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    want, got = requested_kv_config(env), effective_kv_config(log)
    if got != want:
        raise RuntimeError(f"asked for KV {want} but the engine's log says {got}")


def teacher_ids(path: Path) -> list[int]:
    data = path.read_bytes()
    n = struct.unpack_from("<i", data, 0)[0]
    return list(struct.unpack_from(f"<{n}i", data, 4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, epilog="Without a KV option: build the BF16 ref, then compare q8_0 and q4_0. "
                                 "With one: compare only that format against the saved ref.")
    ap.add_argument("--tag", help="names the candidate's output folder and golden_kv_<tag>.json")
    ap.add_argument("--prompts", type=Path, help='JSON [{"id":..., "ids":[...]}]; default: the 16K prefix of fixture_qual_32k.json')
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--kv", choices=KV_NAMES, default=None, help="NCX_KV_TYPE of the candidate")
    add_kv_axis_args(ap)
    ap.add_argument("--ref-dir", type=Path, default=OUT_DIR / "bf16", help="BF16 reference logits")
    ap.add_argument("--teacher-dir", type=Path, default=OUT_DIR / "teacher", help="teacher tids of the reference")
    ap.add_argument("--make-ref", action="store_true", help="(re)generate the BF16 ref; alone, do nothing else")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    single = args.kv is not None or any(getattr(args, name) is not None for name in KV_AXIS_ENV)
    legacy = not single and not args.make_ref
    args.kv = KV_ALIASES.get(args.kv, args.kv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    default_prompts = args.prompts is None and args.max_tokens == 16384
    if args.prompts is None:
        # 16K real-code + Korean needles, well past DSA_TOPK=2048
        fx = json.loads((BENCH_DIR / "fixture_qual_32k.json").read_text(encoding="utf-8"))
        items = [{"id": "code16k", "ids": fx["prefix_ids"]}]
    else:
        items = json.loads(args.prompts.read_text(encoding="utf-8"))
    items = [{"id": p["id"], "ids": p["ids"][:args.max_tokens]} for p in items]
    name = "prompts_16k.json" if default_prompts else f"prompts_{'custom_' if args.prompts else ''}{args.max_tokens}.json"
    prompts_path = OUT_DIR / name
    prompts_path.write_text(json.dumps(items), encoding="utf-8")

    bf16 = argparse.Namespace(ctx=args.ctx, **{name: None for name in KV_AXIS_ENV})
    if legacy or args.make_ref:
        run_golden("bf16", bf16, prompts_path, args.ref_dir, None)
    args.teacher_dir.mkdir(parents=True, exist_ok=True)
    refs = {}
    for p in items:
        ref_bin = args.ref_dir / f"{p['id']}.bin"
        if not ref_bin.exists():
            ap.error(f"no saved ref {ref_bin}: add --make-ref")
        refs[p["id"]] = read_golden_bin(ref_bin)
        tids = args.teacher_dir / f"{p['id']}.tids.bin"
        if legacy or args.make_ref:
            write_teacher_tids(refs[p["id"]], p["ids"], tids)
        elif not tids.exists() or teacher_ids(tids) != p["ids"] or len(refs[p["id"]]) != len(p["ids"]):
            ap.error(f"saved ref/teacher of {p['id']} does not match these prompt tokens: add --make-ref (with its own --ref-dir/--teacher-dir)")
    if args.make_ref and not single:
        print("Saved ref", args.ref_dir, flush=True)
        return

    if legacy:
        candidates = [("q8_0", "q8_0", bf16), ("q4_0", "q4_0", bf16)]
    else:
        kv = args.kv or "bf16"
        label = args.tag or "_".join([kv] + [f"{name}-{getattr(args, name)}" for name in KV_AXIS_ENV if getattr(args, name) is not None])
        if (OUT_DIR / label).resolve() == args.ref_dir.resolve():
            label += "_cand"
        candidates = [(label, kv, args)]

    summary = {"positions_total": sum(len(p["ids"]) for p in items), "dsa_sparse_start": 2048, "formats": {}}
    all_key, tail_key = ("all_16k", "sparse_4k_to_16k") if default_prompts else ("all", "sparse_from_4k")
    for label, kv, axes in candidates:
        cdir = OUT_DIR / label
        run_golden(kv, axes, prompts_path, cdir, args.teacher_dir)
        per_prompt = {}
        for p in items:
            c_rows = read_golden_bin(cdir / f"{p['id']}.bin")
            per_prompt[p["id"]] = {all_key: compare_vs_ref(refs[p["id"]], c_rows, 0)}
            if len(p["ids"]) > 4096:
                per_prompt[p["id"]][tail_key] = compare_vs_ref(refs[p["id"]], c_rows, 4096)
        res = next(iter(per_prompt.values())) if len(items) == 1 else {"prompts": per_prompt}
        if not legacy:
            res = {**res, "kv": kv, **{name: getattr(axes, name) for name in KV_AXIS_ENV}}
        summary["formats"][label] = res
        print(f"[GOLDEN {label}] {res}", flush=True)

    out_json = args.out_json or OUT_DIR / ("golden_kv_summary.json" if legacy else f"golden_kv_{candidates[0][0]}.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved", out_json, flush=True)


if __name__ == "__main__":
    main()
