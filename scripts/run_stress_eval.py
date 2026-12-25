#!/usr/bin/env python3
"""Run a fixture_stress_<depth>.json on `strata-nemochonk serve` (temperature 1.0, top_p 1.0, min_p 0.005), grade every trial and save JSON.

The long prefix is prefilled once (`prefill=1`); every question and seed then RESUMEs it.
Each trial gets `score` (0..1, share of the asked items that are right) and `pass` (all right, and no unclosed
[THINK], repetition loop or garbled text).  Compare KV formats by score: pass alone saturates or floors sooner.

  python3 run_stress_eval.py --tag 256k_q8 --depth 256k --kv q8_0 --dmtp5
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from step1_bench import (DMTP5, KV_ALIASES, KV_AXIS_ENV, TOK_JSON, ServeClient, add_kv_axis_args, effective_kv_config, nt,
                         requested_kv_config, set_kv_env)

BENCH_DIR = Path(__file__).resolve().parent
FOREIGN_SCRIPT = re.compile("[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u4e00-\u9fff]")
HANGUL = re.compile("[\uac00-\ud7a3]")


# ---------------------------------------------------------------- health checks

def token_loop(ids: list[int]) -> bool:
    """The reply ends in an exact cycle of up to 64 tokens, repeated over at least 96 tokens and 7 periods."""
    for p in range(1, 65):
        run, i = 0, len(ids) - 1
        while i >= p and ids[i] == ids[i - p]:
            run, i = run + 1, i - 1
        if run >= max(96, 7 * p):
            return True
    return False


def split_answer(text: str) -> tuple[str, bool]:
    """(what follows the reasoning, True when [THINK] was never closed)."""
    text = text.replace("</s>", "")
    if "[/THINK]" in text:
        return text.rsplit("[/THINK]", 1)[1], False
    if "[THINK]" in text:
        return "", True
    return text, False


def health(text: str, ids: list[int]) -> dict:
    lines = Counter(l.strip() for l in text.splitlines() if len(l.strip()) >= 20)
    return {"unterminated_think": split_answer(text)[1],
            "loop": token_loop(ids) or any(n >= 8 for n in lines.values()),
            "garbled": "\ufffd" in text}


# ---------------------------------------------------------------- task grading

HEAD = r"^[\W_]*(?:\d+[.)][\W_]*)?"      # bullets and numbering before an answer line

def last(pattern: str, text: str) -> str | None:
    found = re.findall(pattern, text, re.M | re.I)
    return found[-1].strip() if found else None


def as_int(s: str | None) -> int | None:
    return int(s.replace(",", "")) if s and s.replace(",", "").isdigit() else None


def grade_s1(gold: dict, ans: str) -> tuple[dict, dict]:
    checks, errors = {}, {}
    for key, want in gold["finals"].items():
        got = as_int(last(rf"{HEAD}{key}\s*[=:]\s*(\d[\d,]*)", ans))
        checks[key] = got == want
        if got != want:
            hist = gold["history"]
            if got is None:
                errors[key] = "missing"
            elif got in hist[key]:
                errors[key] = "stale_version"
            elif any(got in hist[s] for s in gold["siblings"][key]):
                errors[key] = "look_alike_key"
            else:
                errors[key] = f"other_value:{got}"
    fk = gold["first_key"]
    first = as_int(last(rf"FIRST\s+{fk}\s*[=:]\s*(\d[\d,]*)", ans))
    checks["first"] = first == gold["first_value"]
    if not checks["first"]:
        errors["first"] = "missing" if first is None else ("later_version" if first in gold["history"][fk] else f"other_value:{first}")
    checks["sum"] = as_int(last(HEAD + r"SUM\s*[=:]\s*(\d[\d,]*)", ans)) == gold["sum"]
    return checks, errors


def grade_s2(gold: dict, ans: str) -> tuple[dict, dict]:
    def line(name):
        return last(rf"{HEAD}{name}\s*[=:]\s*(.+)$", ans) or ""

    def left(name):
        return re.split(r"->|→", line(name))[0]

    hop2, hop3, fix3 = line("HOP2"), line("HOP3"), line("FIX3")
    checks = {
        "hop1": gold["hop1"] in left("HOP1"),
        "hop2": all(s in hop2 for s in gold["hop2"]),
        "hop3": gold["hop3"] in hop3 and "row_stride" not in hop3,
        "fix3": "pad_elems" in fix3 and bool(re.search(r"/\s*(\(\s*int\s*\)\s*)?(sizeof\s*\(|2\b)|>>\s*1\b", fix3)),
        "hop4": gold["hop4"] in left("HOP4"),
        "row_stride_elems": as_int(last(HEAD + r"ROW_STRIDE_ELEMS\s*[=:]\s*(\d+)", ans)) == gold["row_stride_elems"],
    }
    return checks, {}


def grade_s3(gold: dict, ans: str) -> tuple[dict, dict]:
    got = re.findall(r"PR-\d{4}", last(HEAD + r"ROW_IDS\s*[=:]\s*(.+)$", ans) or "")
    want = gold["row_ids"]
    checks = {f"row:{r}": r in got for r in want}
    extra = [r for r in got if r not in want]
    checks["no_extra_rows"] = bool(got) and not extra
    checks["p99_sum"] = as_int(last(HEAD + r"P99_SUM\s*[=:]\s*(\d[\d,]*)", ans)) == gold["p99_sum"]
    max_row = last(HEAD + r"MAX_BYTES_ROW\s*[=:]\s*(PR-\d{4})", ans)
    checks["max_row"] = max_row == gold["max_row"]
    check = last(HEAD + r"CHECKSUM\s*[=:]\s*(0x[0-9A-Fa-f]+)", ans)
    checks["checksum"] = bool(check) and check.lower() == gold["checksum"].lower()
    errors = {}
    if extra:
        errors["extra_rows"] = [r if r in gold["all_row_ids"] else f"{r}(invented)" for r in extra]
    if check and not checks["checksum"]:
        errors["checksum"] = check
    return checks, errors


def grade_s4(gold: dict, ans: str) -> tuple[dict, dict]:
    calls = list(re.finditer(r"\[TOOL_CALLS\]([A-Za-z0-9_]+)\[ARGS\]", ans))
    args, end = {}, None
    errors = {}
    if calls:
        try:
            start = ans.index("{", calls[0].end())
            args, end = json.JSONDecoder().raw_decode(ans, start)
        except ValueError as exc:
            errors["json"] = str(exc)
    else:
        errors["tool_call"] = "missing"
    args = args if isinstance(args, dict) else {}
    checks = {"one_call": len(calls) == 1 and calls[0].group(1) == gold["name"],
              "no_extra_args": bool(args) and set(args) <= set(gold["args"])}
    for k, v in gold["args"].items():
        checks[k] = args.get(k) == v and type(args.get(k)) is type(v)
    prose = ans
    if calls:
        prose = ans[:calls[0].start()] + (ans[end:] if end else "")
    korean = [l for l in prose.splitlines() if HANGUL.search(l)]
    checks["korean_3_lines"] = len(korean) == 3
    checks["korean_clean"] = bool(korean) and not FOREIGN_SCRIPT.search(prose)
    if args and any(not checks[k] for k in gold["args"]):
        errors["args"] = args
    return checks, errors


GRADERS = {"S1_near_collision": grade_s1, "S2_four_hop_bug": grade_s2, "S3_telemetry": grade_s3, "S4_policy_tool": grade_s4}


def grade(qid: str, gold: dict, text: str, ids: list[int]) -> dict:
    ans = split_answer(text)[0].replace("**", "").replace("`", "")
    checks, errors = GRADERS[qid](gold, ans)
    h = health(text, ids)
    score = sum(checks.values()) / len(checks)
    return {"pass": score == 1.0 and not any(h.values()), "score": round(score, 4), "checks": checks, "errors": errors, **h}


# ---------------------------------------------------------------- run

def effective_kv(log: list[str]) -> str:
    """The KV format name the engine says it allocated (bf16 when it prints none)."""
    return effective_kv_config(log)["kv"]


def summarize(results: list[dict]) -> dict:
    def stats(rs):
        return {"passed": sum(r["grade"]["pass"] for r in rs), "total": len(rs),
                "mean_score": round(sum(r["grade"]["score"] for r in rs) / max(1, len(rs)), 4),
                "length_stops": sum(r["finish"] == "length" for r in rs),
                **{k: sum(r["grade"][k] for r in rs) for k in ("unterminated_think", "loop", "garbled")}}
    return {"overall": stats(results),
            "tasks": {q: stats([r for r in results if r["qid"] == q]) for q in dict.fromkeys(r["qid"] for r in results)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="names res_stress_<tag>.json and log_stress_<tag>.txt")
    ap.add_argument("--depth", choices=["128k", "256k", "480k"], default="128k")
    ap.add_argument("--effort", choices=["low", "high"], default="high", help="reasoning_effort of the prompt")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--tasks", default="S1,S2,S3,S4")
    ap.add_argument("--max-new", type=int, default=None, help="override the per-task reply limit of the fixture")
    ap.add_argument("--ctx", type=int, default=524288)
    ap.add_argument("--kv", default="bf16", help="NCX_KV_TYPE: bf16, q8_0, q4_0, fp8, fp8_e4m3, k8v4, k4v8, kfp8v4, k4vfp8")
    add_kv_axis_args(ap)
    ap.add_argument("--allow-unverified-kv", action="store_true", help="run although the engine's log does not confirm the requested KV format")
    ap.add_argument("--elastic", type=int, default=1, help="NCX_ELASTIC_KV")
    ap.add_argument("--dmtp5", action="store_true")
    ap.add_argument("--spec", type=int, default=1, help="--spec of a --dmtp5 run (without --dmtp5: 0)")
    ap.add_argument("--cpu-experts", type=int, default=None)
    ap.add_argument("--ram-gib", type=float, default=None)
    ap.add_argument("--extra-env", action="append", default=[], metavar="KEY=VALUE", help="repeatable (asymmetric K/V, rotation, ...)")
    args = ap.parse_args()

    fx = json.loads((BENCH_DIR / f"fixture_stress_{args.depth}.json").read_text(encoding="utf-8"))
    wanted = args.tasks.split(",")
    questions = [q for q in fx["questions"] if q["id"].split("_")[0] in wanted]
    if len(questions) != len(wanted):
        ap.error("--tasks takes a comma list of S1,S2,S3,S4")
    seeds = [int(x) for x in args.seeds.split(",")]
    prefix = fx["headers"][args.effort] + fx["body_ids"]
    for q in questions:
        need = len(prefix) + len(q["suffix_ids"]) + (args.max_new or q["max_new"][args.effort])
        if need >= args.ctx:
            ap.error(f"--ctx {args.ctx} is too small: {q['id']} needs {need}")

    kv = KV_ALIASES.get(args.kv.lower(), args.kv.lower())
    env = os.environ.copy()
    set_kv_env(env, kv, args)
    env["NCX_ELASTIC_KV"] = str(args.elastic)
    for item in args.extra_env:
        k, eq, v = item.partition("=")
        if not eq:
            ap.error(f"--extra-env takes KEY=VALUE, not {item!r}")
        env[k] = v
    want = requested_kv_config(env)

    cli_args = ["--ctx", str(args.ctx)]
    cli_args += ["--dmtp5", str(DMTP5), "--spec", str(args.spec)] if args.dmtp5 else ["--spec", "0"]
    if args.cpu_experts is not None:
        cli_args += ["--cpu-experts", str(args.cpu_experts)]
    if args.ram_gib is not None:
        cli_args += ["--ram-gib", str(args.ram_gib)]

    tok = nt.load_hf(TOK_JSON)
    res_path = BENCH_DIR / f"res_stress_{args.tag}.json"
    out = {"tag": args.tag, "depth": args.depth, "prefix_len": fx["prefix_len"], "effort": args.effort, "seeds": seeds,
           "kv_requested": want["kv"], **{name: getattr(args, name) for name in KV_AXIS_ENV}, "kv_config_requested": want,
           "extra_env": args.extra_env, "engine_args": cli_args, "results": []}
    results = out["results"]
    cli = ServeClient(cli_args, env, BENCH_DIR / f"log_stress_{args.tag}.txt")
    try:
        out["startup"] = cli.wait_ready()
        out["kv_effective"] = effective_kv(cli.stderr_lines)
        out["kv_config_effective"] = got = effective_kv_config(cli.stderr_lines)
        if got != want and not args.allow_unverified_kv:
            raise RuntimeError(f"asked for KV {want} but the engine's log says {got} (see --allow-unverified-kv)")
        pre = cli.gen(prefix, 0, prefill_only=True)
        out["prefix_prefill"] = {k: v for k, v in pre.items() if k != "out_ids"}
        print(f"[{args.tag}] prefix {len(prefix)}: {pre['pp_tok_s']} tok/s, VRAM {pre['vram_used_gib']} GiB, kv={out['kv_effective']}", flush=True)
        for q in questions:
            for seed in seeds:
                r = cli.gen(prefix + q["suffix_ids"], args.max_new or q["max_new"][args.effort], temp=1.0, top_p=1.0, min_p=0.005, seed=seed)
                text = tok.decode(r["out_ids"])
                g = grade(q["id"], q["gold"], text, r["out_ids"])
                results.append({"qid": q["id"], "seed": seed, **{k: r[k] for k in ("reused", "gen_tokens", "tg_tok_s", "finish", "wall_s")},
                                "grade": g, "full_text": text})
                if r["reused"] < len(prefix):
                    print(f"  warning: only {r['reused']} of {len(prefix)} prefix tokens were reused", flush=True)
                bad = [k for k, ok in g["checks"].items() if not ok] + [k for k in ("unterminated_think", "loop", "garbled") if g[k]]
                print(f"  [{q['id']} s={seed}] score={g['score']:.2f} pass={g['pass']} gen={r['gen_tokens']} {r['finish']} wrong={bad}", flush=True)
                out["summary"] = summarize(results)
                res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        out["complete"] = True
    except (RuntimeError, TimeoutError, OSError) as exc:
        out["error"] = str(exc)
        print(f"[{args.tag}] ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        cli.close()
        res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if "summary" in out:
        o = out["summary"]["overall"]
        print(f"==> [{args.tag}] {o['passed']}/{o['total']} passed, mean score {o['mean_score']}", flush=True)
    print(f"saved {res_path}", flush=True)
    return 0 if out.get("complete") else 1


if __name__ == "__main__":
    sys.exit(main())
