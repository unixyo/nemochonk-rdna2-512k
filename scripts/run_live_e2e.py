#!/usr/bin/env python3
"""Live production E2E verification against terminal/serve (strata-nemochonk 512K)."""
import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8095"
MODEL_DIR = Path("<MODEL_DIR>")
CFG_PATH = MODEL_DIR / "strata-nemochonk-heretic-compact.json"
ENGINE_LOG = MODEL_DIR / "ncx_engine.log"
SERVER_LOG = Path("<BENCH_DIR>/log_live_e2e_server.txt")
OUT_JSON = Path("<BENCH_DIR>/res_live_e2e.json")
IMG_PATH = Path("<SAMPLE_SCREENSHOT_JPG>")


def read_vram_gib() -> float:
    best = -1.0
    best_tot = 0
    for dev in sorted(Path("/sys/class/drm").glob("card*/device")):
        used_p = dev / "mem_info_vram_used"
        tot_p = dev / "mem_info_vram_total"
        try:
            tot = int(tot_p.read_text().strip())
            used = int(used_p.read_text().strip())
            if tot > best_tot:
                best_tot = tot
                best = used / (1 << 30)
        except OSError:
            pass
    return best


def find_engine_rss_gib() -> tuple[int | None, float]:
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        try:
            cmd = (proc_dir / "cmdline").read_bytes().decode("utf-8", errors="replace").split("\x00")
            if cmd and Path(cmd[0]).name == "strata-nemochonk" and "--serve" in cmd:
                for ln in (proc_dir / "status").read_text().splitlines():
                    if ln.startswith("VmRSS:"):
                        return int(proc_dir.name), int(ln.split()[1]) / (1024.0 * 1024.0)
        except OSError:
            continue
    return None, -1.0


def http_json(method: str, path: str, body=None, headers=None, timeout=600):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers=hdrs, method=method)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip().startswith(("{", "[")) else raw, time.monotonic() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = raw
        return e.code, parsed, time.monotonic() - t0


def wait_ready(proc, timeout=300):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        try:
            st, body, _ = http_json("GET", "/v1/status", timeout=5)
            if st == 200 and isinstance(body, dict):
                ready = body.get("ready") or body.get("status") == "ready" or body.get("engine_ready")
                # Check /health as well
                hst, hbody, _ = http_json("GET", "/health", timeout=5)
                if hst == 200 and (ready or (isinstance(hbody, dict) and hbody.get("status") == "ok")):
                    return body, hbody, time.monotonic() - t0
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError("server did not become ready in time")


def make_code_block(tag: str, n_funcs: int = 160) -> str:
    lines = [f"// Module {tag} synthetic service catalog"]
    for i in range(n_funcs):
        lines.append(
            f"int {tag}_handler_{i:03d}(int req_id, int quota) {{ "
            f"int acc = (req_id * {(i*7+3)%97} + quota) ^ 0x{(i*13+5)&0xff:02x}; "
            f"return acc > 0 ? acc % 1009 : -acc; }}"
        )
    return "\n".join(lines)


def main():
    report = {
        "config_path": str(CFG_PATH),
        "vram_idle_before_gib": round(read_vram_gib(), 4),
        "tests": {},
    }

    if ENGINE_LOG.exists():
        ENGINE_LOG.write_text("")
    srv_f = open(SERVER_LOG, "w")
    proc = subprocess.Popen(
        [str(MODEL_DIR / "start_nemochonk_512k.sh")],
        stdout=srv_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    try:
        status_body, health_body, boot_s = wait_ready(proc, timeout=360)
        # Wait 2s for engine log flush
        time.sleep(2.0)
        vram_ready = read_vram_gib()
        engine_pid, rss_ready = find_engine_rss_gib()
        report["startup"] = {
            "boot_s": round(boot_s, 2),
            "engine_pid": engine_pid,
            "vram_ready_gib": round(vram_ready, 4),
            "rss_ready_gib": round(rss_ready, 3),
            "health": health_body,
            "status_keys": {k: status_body.get(k) for k in ("status", "ready", "model", "model_name", "max_context", "context", "images", "mtp", "vision", "engine") if k in status_body},
        }
        print(f"[READY] boot={boot_s:.1f}s pid={engine_pid} vram={vram_ready:.3f}G rss={rss_ready:.2f}G", flush=True)

        # 1. OpenAI repetition_penalty refusal check (must be 400)
        st, body, dt = http_json("POST", "/v1/chat/completions", {
            "model": "nemochonk-heretic-compact",
            "messages": [{"role": "user", "content": "Say ok"}],
            "repetition_penalty": 1.1,
            "max_tokens": 16,
        })
        report["tests"]["openai_refuse_rep_pen"] = {
            "http_status": st,
            "passed": st == 400,
            "body": body,
        }
        print(f"[T1 refuse rep_pen] status={st} pass={st==400}", flush=True)

        # 2. OpenAI Tool Calling + official sampling defaults (no temperature/top_p/min_p passed -> server applies 1.0/1.0/0.005)
        tools_oai = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 file from disk at the specified absolute path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute file path"},
                        "start_line": {"type": "integer", "description": "1-based start line"},
                    },
                    "required": ["path"],
                },
            },
        }]
        st, body, dt = http_json("POST", "/v1/chat/completions", {
            "model": "nemochonk-heretic-compact",
            "messages": [
                {"role": "system", "content": "You are a concise coding assistant. Always call the tool when asked to inspect a file."},
                {"role": "user", "content": "Please inspect /etc/hostname starting from line 1 using read_file."},
            ],
            "tools": tools_oai,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        choice = (body.get("choices") or [{}])[0] if isinstance(body, dict) else {}
        msg = choice.get("message") or {}
        tcs = msg.get("tool_calls") or []
        tc_ok = (st == 200 and len(tcs) >= 1 and tcs[0].get("function", {}).get("name") == "read_file"
                 and "/etc/hostname" in str(tcs[0].get("function", {}).get("arguments", "")))
        report["tests"]["openai_tool_call"] = {
            "http_status": st,
            "wall_s": round(dt, 2),
            "finish_reason": choice.get("finish_reason"),
            "tool_calls": tcs,
            "reasoning_present": bool(msg.get("reasoning_content") or msg.get("reasoning")),
            "usage": body.get("usage") if isinstance(body, dict) else None,
            "passed": tc_ok,
        }
        print(f"[T2 openai_tool_call] status={st} pass={tc_ok} dt={dt:.2f}s tc={tcs}", flush=True)

        # 3. Anthropic /v1/messages with thinking + tool_use
        tools_anth = [{
            "name": "get_gpu_temp",
            "description": "Return the current GPU junction temperature in Celsius for a device index.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "device_index": {"type": "integer", "description": "GPU index (0-based)"},
                },
                "required": ["device_index"],
            },
        }]
        st, body, dt = http_json("POST", "/v1/messages", {
            "model": "nemochonk-heretic-compact",
            "max_tokens": 512,
            "system": "You are a concise hardware agent. Use tools directly when asked.",
            "messages": [{"role": "user", "content": "Check GPU temperature for device 0 with get_gpu_temp."}],
            "tools": tools_anth,
        }, headers={"anthropic-version": "2023-06-01", "x-api-key": "local-test"})
        blocks = body.get("content") or [] if isinstance(body, dict) else []
        tu = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        th = [b for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"]
        anth_ok = (st == 200 and len(tu) >= 1 and tu[0].get("name") == "get_gpu_temp"
                   and tu[0].get("input", {}).get("device_index") == 0)
        report["tests"]["anthropic_messages_tool_thinking"] = {
            "http_status": st,
            "wall_s": round(dt, 2),
            "stop_reason": body.get("stop_reason") if isinstance(body, dict) else None,
            "thinking_blocks": len(th),
            "tool_use_blocks": tu,
            "usage": body.get("usage") if isinstance(body, dict) else None,
            "passed": anth_ok,
        }
        print(f"[T3 anthropic_messages] status={st} pass={anth_ok} dt={dt:.2f}s stop={body.get('stop_reason') if isinstance(body, dict) else None}", flush=True)

        # 4. Conversation Cache Park & Restore (~5K Chat A -> ~5K Chat B -> Chat A turn 2)
        code_a = make_code_block("alpha", 140)
        code_b = make_code_block("beta", 140)
        msgs_a1 = [
            {"role": "system", "content": "You are a precise code analyst. Answer in one short sentence.\n\n" + code_a + "\n// SECRET_TOKEN_A = AMBER-9412"},
            {"role": "user", "content": "What is SECRET_TOKEN_A? Reply with the exact token only."},
        ]
        st_a1, body_a1, dt_a1 = http_json("POST", "/v1/chat/completions", {
            "model": "nemochonk-heretic-compact",
            "messages": msgs_a1,
            "max_tokens": 256,
            "reasoning_effort": "low",
        })
        ans_a1 = ((body_a1.get("choices") or [{}])[0].get("message") or {}).get("content", "") if isinstance(body_a1, dict) else ""

        msgs_b1 = [
            {"role": "system", "content": "You are a precise code analyst. Answer in one short sentence.\n\n" + code_b + "\n// SECRET_TOKEN_B = COBALT-3827"},
            {"role": "user", "content": "What is SECRET_TOKEN_B? Reply with the exact token only."},
        ]
        st_b1, body_b1, dt_b1 = http_json("POST", "/v1/chat/completions", {
            "model": "nemochonk-heretic-compact",
            "messages": msgs_b1,
            "max_tokens": 256,
            "reasoning_effort": "low",
        })
        ans_b1 = ((body_b1.get("choices") or [{}])[0].get("message") or {}).get("content", "") if isinstance(body_b1, dict) else ""

        # Return to Chat A -> should restore parked Chat A over PCIe!
        msgs_a2 = msgs_a1 + [
            {"role": "assistant", "content": ans_a1 or "AMBER-9412"},
            {"role": "user", "content": "Confirm SECRET_TOKEN_A and the prefix name of the handlers in this file (alpha or beta)."},
        ]
        st_a2, body_a2, dt_a2 = http_json("POST", "/v1/chat/completions", {
            "model": "nemochonk-heretic-compact",
            "messages": msgs_a2,
            "max_tokens": 256,
            "reasoning_effort": "low",
        })
        ans_a2 = ((body_a2.get("choices") or [{}])[0].get("message") or {}).get("content", "") if isinstance(body_a2, dict) else ""
        vram_after_conv = read_vram_gib()
        a2_cached = ((body_a2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) if isinstance(body_a2, dict) else 0
        elog_now = ENGINE_LOG.read_text(errors="replace") if ENGINE_LOG.exists() else ""
        restore_logged = "conv-cache: restored " in elog_now
        park_ok = (st_a1 == 200 and st_b1 == 200 and st_a2 == 200
                   and "AMBER-9412" in ans_a1 and "COBALT-3827" in ans_b1
                   and "AMBER-9412" in ans_a2 and "alpha" in ans_a2.lower()
                   and a2_cached >= 6000 and restore_logged)
        report["tests"]["conversation_park_restore"] = {
            "a1": {"status": st_a1, "wall_s": round(dt_a1, 2), "ans": ans_a1.strip(), "usage": body_a1.get("usage") if isinstance(body_a1, dict) else None},
            "b1": {"status": st_b1, "wall_s": round(dt_b1, 2), "ans": ans_b1.strip(), "usage": body_b1.get("usage") if isinstance(body_b1, dict) else None},
            "a2": {"status": st_a2, "wall_s": round(dt_a2, 2), "ans": ans_a2.strip(), "cached_tokens": a2_cached, "restore_logged": restore_logged, "usage": body_a2.get("usage") if isinstance(body_a2, dict) else None},
            "vram_after_conv_gib": round(vram_after_conv, 4),
            "passed": park_ok,
        }
        print(f"[T4 conv_park_restore] pass={park_ok} cached={a2_cached} restore_log={restore_logged} a1={dt_a1:.2f}s b1={dt_b1:.2f}s a2={dt_a2:.2f}s", flush=True)

        # 5. CPU-Offloaded Vision query + VRAM delta check
        vram_before_vis = read_vram_gib()
        _, rss_before_vis = find_engine_rss_gib()
        b64 = base64.b64encode(IMG_PATH.read_bytes()).decode("ascii")
        st_v, body_v, dt_v = http_json("POST", "/v1/chat/completions", {
            "model": "nemochonk-heretic-compact",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe what application/website is shown in this screenshot, mention the notebook filename in the top-left if visible, and mention what GPU RAM usage is shown on the right panel."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        vram_after_vis = read_vram_gib()
        _, rss_after_vis = find_engine_rss_gib()
        ans_v = ((body_v.get("choices") or [{}])[0].get("message") or {}).get("content", "") if isinstance(body_v, dict) else ""
        low_v = ans_v.lower()
        vis_ok = (st_v == 200 and "colab" in low_v and "untitled2" in low_v and "38.6" in low_v
                  and (vram_after_vis - vram_before_vis) < 0.05)
        report["tests"]["cpu_vision_multimodal"] = {
            "http_status": st_v,
            "wall_s": round(dt_v, 2),
            "vram_before_gib": round(vram_before_vis, 4),
            "vram_after_gib": round(vram_after_vis, 4),
            "vram_delta_gib": round(vram_after_vis - vram_before_vis, 4),
            "rss_before_gib": round(rss_before_vis, 3),
            "rss_after_gib": round(rss_after_vis, 3),
            "answer": ans_v.strip(),
            "usage": body_v.get("usage") if isinstance(body_v, dict) else None,
            "passed": vis_ok,
        }
        print(f"[T5 cpu_vision] status={st_v} pass={vis_ok} dt={dt_v:.2f}s vram_delta={vram_after_vis-vram_before_vis:+.4f}G ans={ans_v.strip()[:140]!r}", flush=True)

        # Grab key engine log lines
        time.sleep(1.0)
        elog = ENGINE_LOG.read_text(errors="replace") if ENGINE_LOG.exists() else ""
        key_lines = [ln for ln in elog.splitlines() if any(k in ln for k in (
            "[ncx]", "INFO ", "READY ", "conv-cache", "park", "Park", "vision", "Vision", "SharedSignalPool", "ERR"
        ))]
        report["engine_log_highlights"] = key_lines[-80:]
    finally:
        forced_kill = False
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            forced_kill = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait(timeout=5)
        srv_f.close()
        time.sleep(2.0)
        report["shutdown"] = {"return_code": rc, "forced_kill": forced_kill}
        report["vram_idle_after_gib"] = round(read_vram_gib(), 4)
        leftover = subprocess.run(["pgrep", "-f", "strata-nemochonk"], capture_output=True, text=True).stdout.strip()
        report["leftover_engine_pids"] = leftover.splitlines() if leftover else []
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[SHUTDOWN] rc={rc} forced={forced_kill} vram_after={report['vram_idle_after_gib']}G leftover={report['leftover_engine_pids']}", flush=True)
    tests = report.get("tests", {})
    all_passed = bool(tests) and all(bool(v.get("passed")) for v in tests.values())
    clean_stop = (report.get("shutdown", {}).get("return_code") == 0
                  and not report.get("shutdown", {}).get("forced_kill")
                  and not report.get("leftover_engine_pids"))
    if not (all_passed and clean_stop):
        print(f"[FAIL] all_passed={all_passed} clean_stop={clean_stop}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
