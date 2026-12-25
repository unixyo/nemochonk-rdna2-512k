#!/usr/bin/env python3
"""Step 1 Empirical Runner for NemoChonk Long-Context & KV Evaluation on RX 6900 XT.

Modes:
  - speed: Incremental 4K -> 32K -> 128K -> 256K -> 496K prefill/decode/VRAM/reset curve
           using `strata-nemochonk serve` with official sampling (temp=1.0, top_p=1.0, min_p=0.005).
  - qual:  Real long-context quality evaluation (Multi-needle, Code Bug, Tool-Call, Korean QA)
           across seeds 101/202/303 under official sampling (temp=1.0, top_p=1.0, min_p=0.005),
           reusing 100% of the long prefix via `prefill=1` + prefix-cache RESUME!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path("<REPO_ROOT>")
EXE = Path(os.environ.get("NCX_BENCH_EXE", str(REPO / "build-hip" / "strata-nemochonk")))
MODEL = Path("<MODEL_DIR>/Concise-NemoChonk-Nano-95B-A7B-Heretic-Uncensored-Compact.strata")
DMTP5 = Path("<MODEL_DIR>/NemoChonk-Nano-95B-A7B-DMTP5.strata")
TOK_JSON = Path("<MODEL_DIR>/tokenizer/tokenizer.json")
BENCH_DIR = Path("<BENCH_DIR>")

sys.path.insert(0, str(REPO / "terminal"))
from tools import nemochonk_tokenizer as nt  # noqa: E402


def read_vram_gib() -> tuple[float, float]:
    used = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text().strip())
    tot = int(Path("/sys/class/drm/card1/device/mem_info_vram_total").read_text().strip())
    return used / (1 << 30), tot / (1 << 30)


def read_rss_gib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def read_host_avail_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


class ServeClient:
    def __init__(self, args: list[str], env: dict[str, str], log_path: Path):
        self.log_path = log_path
        self.stderr_lines: list[str] = []
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(
            [str(EXE), "serve", "--model", str(MODEL), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._err_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._err_thread.start()
        self.info_line = ""
        self.ready_line = ""
        self.boot_s = 0.0

    def _pump_stderr(self) -> None:
        with self.log_path.open("w", encoding="utf-8") as lf:
            assert self.proc.stderr is not None
            for line in self.proc.stderr:
                lf.write(line)
                lf.flush()
                with self._lock:
                    self.stderr_lines.append(line.rstrip("\n"))

    def wait_ready(self, timeout_s: float = 600.0) -> dict:
        t0 = time.monotonic()
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait(timeout=5)
                raise RuntimeError(f"Engine exited early rc={rc}; tail stderr:\n" + "\n".join(self.stderr_lines[-30:]))
            s = line.strip()
            if s.startswith("INFO "):
                self.info_line = s
            elif s.startswith("READY "):
                self.ready_line = s
                self.boot_s = time.monotonic() - t0
                break
            if time.monotonic() - t0 > timeout_s:
                self.close()
                raise TimeoutError("Timed out waiting for READY")
        v_used, v_tot = read_vram_gib()
        rss = read_rss_gib(self.proc.pid)
        return {
            "boot_s": round(self.boot_s, 2),
            "info": self.info_line,
            "ready": self.ready_line,
            "vram_used_gib": round(v_used, 3),
            "vram_total_gib": round(v_tot, 3),
            "rss_gib": round(rss, 2),
            "host_avail_gib": round(read_host_avail_gib(), 2),
            "key_logs": [l for l in self.stderr_lines if any(k in l for k in ("[ncx] PLAN:", "[ncx] KV", "[ncx] elastic", "pool:", "pinned", "pageable", "SSD", "serve:", "auto-selected", "DMTP"))],
        }

    def gen(
        self,
        ids: list[int],
        max_new: int,
        *,
        temp: float = 1.0,
        top_p: float = 1.0,
        min_p: float = 0.005,
        seed: int = 101,
        prefill_only: bool = False,
    ) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        opts = [f"temperature={temp}", f"top_p={top_p}", f"min_p={min_p}", f"seed={seed}"]
        if prefill_only:
            opts.append("prefill=1")
        csv = ",".join(str(x) for x in ids)
        cmd = f"GEN {max_new} {' '.join(opts)} {csv}\n"
        t0 = time.monotonic()
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()

        reused = 0
        out_ids: list[int] = []
        done_fields: list[str] = []
        last_pp = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"Engine died mid-GEN rc={rc}; tail stderr:\n" + "\n".join(self.stderr_lines[-30:]))
            s = line.strip()
            if s.startswith("RESUME "):
                reused = int(s.split()[1])
            elif s.startswith("PP "):
                last_pp = s
            elif s.startswith("T "):
                out_ids.append(int(s.split()[1]))
            elif s.startswith("DONE "):
                done_fields = s.split()
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"Engine returned {s}")
        wall_s = time.monotonic() - t0
        v_used, _ = read_vram_gib()
        # DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups> ...
        gen_n = int(done_fields[1])
        prompt_n = int(done_fields[2])
        pp_ms = float(done_fields[3])
        tg_ms = float(done_fields[4])
        finish = done_fields[5]
        mtp_acc = int(done_fields[6])
        mtp_drf = int(done_fields[7])
        reused_d = int(done_fields[8])
        exp_hits = int(done_fields[9]) if len(done_fields) > 9 else 0
        exp_look = int(done_fields[10]) if len(done_fields) > 10 else 0
        new_pp = prompt_n - reused_d
        return {
            "prompt_tokens": prompt_n,
            "reused": reused_d,
            "new_prompt_tokens": new_pp,
            "gen_tokens": gen_n,
            "pp_ms": round(pp_ms, 2),
            "pp_tok_s": round(new_pp / (pp_ms / 1000.0), 2) if pp_ms > 0 and new_pp > 0 else 0.0,
            "tg_ms": round(tg_ms, 2),
            "tg_tok_s": round(gen_n / (tg_ms / 1000.0), 2) if tg_ms > 0 and gen_n > 0 else 0.0,
            "finish": finish,
            "mtp_acc": mtp_acc,
            "mtp_drafted": mtp_drf,
            "expert_hit_rate": round(exp_hits / exp_look, 4) if exp_look > 0 else None,
            "vram_used_gib": round(v_used, 3),
            "rss_gib": round(read_rss_gib(self.proc.pid), 2),
            "wall_s": round(wall_s, 2),
            "out_ids": out_ids,
        }

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self._err_thread.join(timeout=5)


def score_answer(q: dict, text: str) -> dict:
    # Strip thinking block if closed, keep full text for inspection
    after_think = text.split("[/THINK]", 1)[1] if "[/THINK]" in text else text
    if q.get("expect_tool"):
        exp = q["expect_tool"]
        m = re.search(r"\[TOOL_CALLS\]([A-Za-z0-9_]+)\[ARGS\](\{.*?\})", after_think, re.S)
        if not m:
            # Also try parsing JSON if tool call marker is stripped or formatted differently
            return {"pass": False, "reason": "missing_tool_call_marker", "answer_head": after_think[:300]}
        name, raw_json = m.group(1), m.group(2)
        try:
            parsed = json.loads(raw_json)
        except Exception as exc:
            return {"pass": False, "reason": f"bad_json:{exc}", "tool_name": name, "raw": raw_json[:200]}
        ok = (name == exp["name"]) and all(parsed.get(k) == v for k, v in exp["args"].items())
        return {"pass": ok, "tool_name": name, "parsed": parsed, "expected": exp}
    must = q.get("must_contain") or []
    hits = [m for m in must if m in after_think]
    miss = [m for m in must if m not in after_think]
    # Check for obvious garbling (excessive non-ASCII replacement chars or degenerate repetition)
    garbled = ("\ufffd" in after_think) or (len(after_think) > 100 and len(set(after_think[-80:])) < 6)
    return {
        "pass": (len(miss) == 0) and (not garbled),
        "hits": hits,
        "miss": miss,
        "garbled": garbled,
        "answer_head": after_think.strip()[:320],
    }


KV_ALIASES = {"q8": "q8_0", "q4": "q4_0", "fp8_e4m3": "fp8"}
KV_PAIRS = {("q8_0", "q4_0"): "k8v4", ("q4_0", "q8_0"): "k4v8", ("fp8", "q4_0"): "kfp8v4", ("q4_0", "fp8"): "k4vfp8"}
KV_NAMES = ["bf16", "q8_0", "q4_0", "fp8", *KV_PAIRS.values(), *KV_ALIASES]
KV_AXIS_ENV = {"kv_k": "NCX_KV_K_TYPE", "kv_v": "NCX_KV_V_TYPE", "idx_k": "NCX_IDX_K_TYPE", "kv_rot": "NCX_KV_ROT"}


def add_kv_axis_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--kv-k", choices=["bf16", "q8", "q8_0", "q4", "q4_0", "fp8", "fp8_e4m3"], default=None, help="NCX_KV_K_TYPE")
    p.add_argument("--kv-v", choices=["bf16", "q8", "q8_0", "q4", "q4_0", "fp8", "fp8_e4m3"], default=None, help="NCX_KV_V_TYPE")
    p.add_argument("--idx-k", choices=["bf16", "fp8_g64"], default=None, help="NCX_IDX_K_TYPE")
    p.add_argument("--kv-rot", type=int, choices=[0, 64, 128], default=None, help="NCX_KV_ROT")


def set_kv_env(env: dict[str, str], kv: str, args: argparse.Namespace) -> None:
    """Only --kv and the axis options decide the format: inherited per-axis variables are dropped."""
    env["NCX_KV_TYPE"] = kv
    for name, var in KV_AXIS_ENV.items():
        env.pop(var, None)
        if getattr(args, name) is not None:
            env[var] = str(getattr(args, name))


def requested_kv_config(env: dict[str, str]) -> dict:
    """What the NCX_KV_* variables ask for, in the engine's canonical names."""
    canon = lambda s: KV_ALIASES.get(s.lower(), s.lower())
    both = canon(env.get("NCX_KV_TYPE") or "bf16")
    k, v = next((pair for pair, name in KV_PAIRS.items() if name == both), (both, both))
    k = canon(env.get("NCX_KV_K_TYPE") or k)
    v = canon(env.get("NCX_KV_V_TYPE") or v)
    return {"kv": k if k == v else KV_PAIRS.get((k, v), "asym"), "k": k, "v": v,
            "idx_k": (env.get("NCX_IDX_K_TYPE") or "bf16").lower(), "rot": int(env.get("NCX_KV_ROT") or 0)}


def effective_kv_config(log: list[str]) -> dict:
    """What the engine says it allocated; it prints nothing for a plain BF16 cache."""
    for line in log:
        m = (re.search(r"\[ncx\] KV cache type: (\S+)(?: \(k=(\S+) v=(\S+) idx_k=(\S+) rot=(\d+)\))?", line)
             or re.search(r"\[ncx\] elastic KV .*kv=([^\s)]+)", line))
        if not m:
            continue
        g = m.groups()
        name = g[0].lower()
        if len(g) > 1 and g[1]:
            return {"kv": name, "k": g[1], "v": g[2], "idx_k": g[3], "rot": int(g[4])}
        if "elastic KV" in line and any("[ncx] KV cache type:" in other for other in log):
            continue
        k, v = next((pair for pair, n in KV_PAIRS.items() if n == name), (name, name))
        return {"kv": name, "k": k, "v": v, "idx_k": "bf16", "rot": 0}
    return {"kv": "bf16", "k": "bf16", "v": "bf16", "idx_k": "bf16", "rot": 0}


def run_speed(args: argparse.Namespace) -> None:
    fx = json.loads((BENCH_DIR / "fixture_speed_496k.json").read_text(encoding="utf-8"))
    stream = fx["stream_ids"]
    suffix = fx["suffix_ids"]

    env = os.environ.copy()
    set_kv_env(env, args.kv, args)
    env["NCX_ELASTIC_KV"] = str(args.elastic)
    if args.extra_env:
        for kv in args.extra_env:
            k, v = kv.split("=", 1)
            env[k] = v

    cli_args = ["--ctx", str(args.ctx)]
    if args.dmtp5:
        cli_args += ["--dmtp5", str(DMTP5), "--spec", str(args.spec)]
    else:
        cli_args += ["--spec", "0"]
    if args.cpu_experts is not None:
        cli_args += ["--cpu-experts", str(args.cpu_experts)]
    if args.ram_gib is not None:
        cli_args += ["--ram-gib", str(args.ram_gib)]

    log_path = BENCH_DIR / f"log_speed_{args.tag}.txt"
    cli = ServeClient(cli_args, env, log_path)
    out = {"tag": args.tag, "ctx": args.ctx, "kv": args.kv, "elastic": args.elastic, "dmtp5": args.dmtp5, "spec": args.spec, "cpu_experts": args.cpu_experts,
           **{name: getattr(args, name) for name in KV_AXIS_ENV}, "kv_config_requested": requested_kv_config(env)}
    try:
        out["startup"] = cli.wait_ready()
        out["kv_config_effective"] = effective_kv_config(cli.stderr_lines)
        print(f"[{args.tag}] READY in {out['startup']['boot_s']}s | VRAM={out['startup']['vram_used_gib']} GiB | RSS={out['startup']['rss_gib']} GiB", flush=True)
        for l in out["startup"]["key_logs"]:
            print(f"  {l}", flush=True)

        depths = [int(x) for x in args.depths.split(",")]
        points = []
        for d in depths:
            if d + len(suffix) + args.gen >= args.ctx:
                continue
            # 1) Prefill exact checkpoint at d tokens
            r_pp = cli.gen(stream[:d], 0, prefill_only=True)
            # 2) Decode from d using prefix-cache RESUME under official recommended sampling
            r_tg = cli.gen(stream[:d] + suffix, args.gen, temp=1.0, top_p=1.0, min_p=0.005, seed=101)
            r_tg_clean = {k: v for k, v in r_tg.items() if k != "out_ids"}
            r_pp_clean = {k: v for k, v in r_pp.items() if k != "out_ids"}
            pt = {"depth": d, "prefill": r_pp_clean, "decode_sampled": r_tg_clean}
            points.append(pt)
            print(
                f"  [depth={d:>6d}] PP={r_pp_clean['pp_tok_s']:7.1f} tok/s (new={r_pp_clean['new_prompt_tokens']}, {r_pp_clean['pp_ms']/1000:.1f}s) | "
                f"TG(temp=1.0)={r_tg_clean['tg_tok_s']:6.2f} tok/s (mtp {r_tg_clean['mtp_acc']}/{r_tg_clean['mtp_drafted']}, hit={r_tg_clean['expert_hit_rate']}) | "
                f"VRAM={r_tg_clean['vram_used_gib']:.3f} GiB",
                flush=True,
            )
        out["points"] = points

        # Trigger reset() with a completely different short prompt
        reset_prompt = [1, 3, 1001, 1002, 1003, 1004, 4]
        r_rst = cli.gen(reset_prompt, 16, temp=1.0, top_p=1.0, min_p=0.005, seed=101)
        out["after_reset"] = {k: v for k, v in r_rst.items() if k != "out_ids"}
        print(f"  [after_reset] VRAM={out['after_reset']['vram_used_gib']:.3f} GiB | TG={out['after_reset']['tg_tok_s']:.2f} tok/s", flush=True)
    finally:
        cli.close()

    res_path = BENCH_DIR / f"res_speed_{args.tag}.json"
    res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {res_path}", flush=True)


def run_qual(args: argparse.Namespace) -> None:
    tok = nt.load_hf(TOK_JSON)
    fx = json.loads((BENCH_DIR / f"fixture_qual_{args.depth_label}.json").read_text(encoding="utf-8"))
    prefix_ids = fx["prefix_ids"]
    questions = fx["questions"]
    seeds = [int(x) for x in args.seeds.split(",")]

    env = os.environ.copy()
    set_kv_env(env, args.kv, args)
    env["NCX_ELASTIC_KV"] = str(args.elastic)
    if args.extra_env:
        for kv in args.extra_env:
            k, v = kv.split("=", 1)
            env[k] = v

    cli_args = ["--ctx", str(args.ctx)]
    if args.dmtp5:
        cli_args += ["--dmtp5", str(DMTP5), "--spec", str(args.spec)]
    else:
        cli_args += ["--spec", "0"]
    if args.cpu_experts is not None:
        cli_args += ["--cpu-experts", str(args.cpu_experts)]

    log_path = BENCH_DIR / f"log_qual_{args.tag}.txt"
    cli = ServeClient(cli_args, env, log_path)
    out = {
        "tag": args.tag,
        "depth_label": args.depth_label,
        "prefix_len": fx["prefix_len"],
        "ctx": args.ctx,
        "kv": args.kv,
        **{name: getattr(args, name) for name in KV_AXIS_ENV},
        "kv_config_requested": requested_kv_config(env),
        "elastic": args.elastic,
        "seeds": seeds,
    }
    try:
        out["startup"] = cli.wait_ready()
        out["kv_config_effective"] = effective_kv_config(cli.stderr_lines)
        print(f"[{args.tag}] READY ({out['startup']['boot_s']}s, VRAM={out['startup']['vram_used_gib']} GiB)", flush=True)
        # 1) Prefill the full needle-laden prefix once and checkpoint it!
        r_pref = cli.gen(prefix_ids, 0, prefill_only=True)
        out["prefix_prefill"] = {k: v for k, v in r_pref.items() if k != "out_ids"}
        print(
            f"  [prefix {fx['prefix_len']}] PP={out['prefix_prefill']['pp_tok_s']} tok/s "
            f"({out['prefix_prefill']['pp_ms']/1000:.1f}s) | VRAM={out['prefix_prefill']['vram_used_gib']} GiB",
            flush=True,
        )

        results = []
        n_pass = 0
        n_total = 0
        for q in questions:
            for sd in seeds:
                r = cli.gen(prefix_ids + q["suffix_ids"], q["max_new"], temp=1.0, top_p=1.0, min_p=0.005, seed=sd)
                text = tok.decode(r["out_ids"])
                sc = score_answer(q, text)
                n_total += 1
                if sc["pass"]:
                    n_pass += 1
                rec = {
                    "qid": q["id"],
                    "seed": sd,
                    "reused": r["reused"],
                    "gen_tokens": r["gen_tokens"],
                    "tg_tok_s": r["tg_tok_s"],
                    "finish": r["finish"],
                    "score": sc,
                    "full_text": text,
                }
                results.append(rec)
                print(
                    f"  [{q['id']} s={sd}] pass={sc['pass']} reused={r['reused']} gen={r['gen_tokens']} ({r['tg_tok_s']} t/s) "
                    f"miss={sc.get('miss', sc.get('reason', ''))}",
                    flush=True,
                )
        out["results"] = results
        out["summary"] = {"passed": n_pass, "total": n_total, "pass_rate": round(n_pass / max(1, n_total), 4)}
        print(f"==> [{args.tag}] QUAL SUMMARY: {n_pass}/{n_total} ({100*n_pass/max(1,n_total):.1f}%)", flush=True)
    finally:
        cli.close()

    res_path = BENCH_DIR / f"res_qual_{args.tag}.json"
    res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {res_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("speed", "qual"):
        p = sub.add_parser(name)
        p.add_argument("--tag", required=True)
        p.add_argument("--ctx", type=int, default=524288)
        p.add_argument("--kv", choices=KV_NAMES, default="bf16")
        add_kv_axis_args(p)
        p.add_argument("--elastic", type=int, default=1)
        p.add_argument("--dmtp5", action="store_true")
        p.add_argument("--spec", type=int, default=1)
        p.add_argument("--cpu-experts", type=int, default=None)
        p.add_argument("--ram-gib", type=float, default=None)
        p.add_argument("--extra-env", action="append", default=[])
        if name == "speed":
            p.add_argument("--depths", default="4096,32768,131072,262144,491520")
            p.add_argument("--gen", type=int, default=64)
        else:
            p.add_argument("--depth-label", choices=["32k", "128k", "256k", "480k"], default="128k")
            p.add_argument("--seeds", default="101,202,303")
    args = ap.parse_args()
    args.kv = KV_ALIASES.get(args.kv, args.kv)
    if args.mode == "speed":
        run_speed(args)
    else:
        run_qual(args)


if __name__ == "__main__":
    main()
