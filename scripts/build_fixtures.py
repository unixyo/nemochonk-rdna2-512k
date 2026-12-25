#!/usr/bin/env python3
"""Build deterministic real-codebase + Korean/English long-context evaluation fixtures for NemoChonk.

Creates tokenized prefix blocks (exact multiples of 4096 tokens so `strata-nemochonk serve`
hits 100% prefix-cache RESUME) at 32K, 128K, 256K, and 480K with embedded multi-depth needles,
agentic code bug traces, tool-call targets, and Korean technical notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path("<REPO_ROOT>")
TOK_JSON = Path("<MODEL_DIR>/tokenizer/tokenizer.json")
OUT_DIR = Path("<BENCH_DIR>")

sys.path.insert(0, str(REPO / "terminal"))
from tools import nemochonk_tokenizer as nt  # noqa: E402


NEEDLES = [
    {
        "depth": 0.10,
        "id": "N1_alpha",
        "text": (
            "\n\n// [INTERNAL TELEMETRY NOTE #A1]\n"
            "// Cluster codename: HELIOS-7391, calibration offset: 4182, primary maintainer: Sora-Kim.\n"
            "// 한국어 운용 메모: 1차 냉각 루프 임계 온도는 섭씨 74.5도이며 비상 차단 코드는 '청람-882'이다.\n\n"
        ),
    },
    {
        "depth": 0.35,
        "id": "N2_codebug",
        "text": (
            "\n\n/* [SERVICE MODULE: scheduler/quota_guard.cpp] */\n"
            "constexpr int kMaxBurstTickets = 640;\n"
            "constexpr int kDefaultWindowMs = 1500;\n"
            "int compute_effective_quota(int base_tickets, int retry_count) {\n"
            "    // BUG_INJECTED_TAG: retry_count is added instead of subtracted, causing quota inflation under storm\n"
            "    int adjusted = base_tickets + retry_count * 17;\n"
            "    return adjusted > kMaxBurstTickets ? kMaxBurstTickets : adjusted;\n"
            "}\n"
            "/* Audit ticket ID: QG-9047, patch_target_repo: strata-core-edge, priority_weight: 2059 */\n\n"
        ),
    },
    {
        "depth": 0.65,
        "id": "N3_korean_spec",
        "text": (
            "\n\n# [한국어 아키텍처 회의록 — 2026-12-24 비공개 초안]\n"
            "- 프로젝트 코드: 은하수-409\n"
            "- 저장소 배치 원칙: 핫 가중치는 SN850X에, 콜드 아카이브는 KIOXIA에 보관한다.\n"
            "- 검증 체크섬 키: K-5519-ZETA (보조 숫자 합산용 값: 3174)\n"
            "- 금지 규칙: 리페티션 페널티(repetition_penalty)는 구조 토큰을 망가뜨리므로 절대 켜지 않는다.\n\n"
        ),
    },
    {
        "depth": 0.88,
        "id": "N4_tool_target",
        "text": (
            "\n\n// [DEPLOYMENT MANIFEST OVERRIDE #D4]\n"
            "// When patching quota_guard.cpp, call tool `apply_hotfix` with:\n"
            "//   service_name = \"quota-guard-v4\"\n"
            "//   ticket_id = \"QG-9047\"\n"
            "//   rollback_window_sec = 420\n"
            "//   canary_percent = 15\n"
            "//   numeric_token_d4 = 1085\n"
            "// 한국어 주의사항: 배포 직후 반드시 헬스체크 엔드포인트 `/healthz/deep`를 3회 확인한다.\n\n"
        ),
    },
]

# Sum of the 4 numeric values: 4182 + 2059 + 3174 + 1085 = 10500
EXPECTED_SUM = 4182 + 2059 + 3174 + 1085

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "apply_hotfix",
            "description": "Apply a verified hotfix manifest to a production service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {"type": "string"},
                    "ticket_id": {"type": "string"},
                    "rollback_window_sec": {"type": "integer"},
                    "canary_percent": {"type": "integer"},
                },
                "required": ["service_name", "ticket_id", "rollback_window_sec", "canary_percent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Fetch recent telemetry metrics for a cluster.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster": {"type": "string"},
                    "window_minutes": {"type": "integer"},
                },
                "required": ["cluster", "window_minutes"],
            },
        },
    },
]

QUESTIONS = [
    {
        "id": "T1_multi_needle",
        "max_new": 640,
        "prompt": (
            "\n\n---\nNow answer strictly based on the long document above. "
            "List these 4 exact values and their exact integer sum:\n"
            "1) Cluster codename and calibration offset from TELEMETRY NOTE #A1\n"
            "2) priority_weight from quota_guard.cpp\n"
            "3) 보조 숫자 합산용 값 from the Korean architecture memo\n"
            "4) numeric_token_d4 from DEPLOYMENT MANIFEST OVERRIDE #D4\n"
            "5) Exact sum of the 4 integers (calibration_offset + priority_weight + 보조숫자 + numeric_token_d4).\n"
            "Format concisely on separate lines."
        ),
        "must_contain": ["HELIOS-7391", "4182", "2059", "3174", "1085", str(EXPECTED_SUM)],
    },
    {
        "id": "T2_code_bug",
        "max_new": 640,
        "prompt": (
            "\n\n---\nFrom the codebase above, locate `scheduler/quota_guard.cpp`. "
            "State: (a) the exact function name with the bug, (b) what arithmetic operation is wrong and what multiplier is used, "
            "(c) the value of `kMaxBurstTickets`, and (d) the exact 1-line C++ fix."
        ),
        "must_contain": ["compute_effective_quota", "640", "17", "retry_count"],
    },
    {
        "id": "T3_tool_call",
        "max_new": 512,
        "prompt": (
            "\n\n---\nAccording to DEPLOYMENT MANIFEST OVERRIDE #D4 in the context above, "
            "invoke the required tool right now with the exact parameters specified. Do not explain; only call the tool."
        ),
        "expect_tool": {
            "name": "apply_hotfix",
            "args": {
                "service_name": "quota-guard-v4",
                "ticket_id": "QG-9047",
                "rollback_window_sec": 420,
                "canary_percent": 15,
            },
        },
    },
    {
        "id": "T4_korean_qa",
        "max_new": 640,
        "prompt": (
            "\n\n---\n위 장문 문서에 흩어져 있는 한국어 메모들을 근거로 다음 4가지를 한국어로 정확히 답해 줘:\n"
            "1) 1차 냉각 루프 임계 온도와 비상 차단 코드\n"
            "2) 한국어 아키텍처 회의록의 프로젝트 코드와 검증 체크섬 키\n"
            "3) 핫 가중치와 콜드 아카이브를 각각 어느 저장소에 두는지\n"
            "4) 배포 직후 확인해야 하는 헬스체크 엔드포인트와 확인 횟수"
        ),
        "must_contain": ["74.5", "청람-882", "은하수-409", "K-5519-ZETA", "SN850X", "KIOXIA", "/healthz/deep", "3"],
    },
]


def collect_real_corpus_files() -> list[Path]:
    """Gather diverse real source and doc files from nemochonk-rdna2 (deterministic order)."""
    roots = [
        REPO / "engine" / "src" / "nemochonk" / "ncx",
        REPO / "engine" / "src" / "nemochonk",
        REPO / "terminal" / "serve",
        REPO / "terminal" / "strata_control",
        REPO / "docs",
    ]
    exts = {".cu", ".cuh", ".hpp", ".cpp", ".inc", ".py", ".md"}
    seen: set[Path] = set()
    files: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix in exts and p not in seen and p.stat().st_size < 400_000:
                seen.add(p)
                files.append(p)
    return files


def build_raw_haystack_ids(tok, target_tokens: int) -> list[int]:
    files = collect_real_corpus_files()
    out: list[int] = []
    pass_idx = 0
    while len(out) < target_tokens:
        for p in files:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            header = f"\n\n===== FILE (pass {pass_idx}): {p.relative_to(REPO)} =====\n"
            # Avoid literal special tokens inside raw text
            clean = (header + txt).replace("[INST]", "(INST)").replace("[/INST]", "(/INST)").replace("</s>", "(/s)").replace("<s>", "(s)")
            ids = tok.encode(clean, parse_special=False)
            out.extend(ids)
            if len(out) >= target_tokens:
                break
        pass_idx += 1
    return out[:target_tokens]


def build_prefix_with_needles(tok, haystack_ids: list[int], prefix_len: int, reasoning_effort: str = "low") -> list[int]:
    """Build exact-length prefix ending mid-[INST] (exact multiple of 4096) with 4 needles at 10/35/65/88%."""
    assert prefix_len % 4096 == 0
    # Header with Tekken v15 control tokens matching nemochonk_tokenizer.py:
    # <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS] [MODEL_SETTINGS]...[/MODEL_SETTINGS] [INST] ...
    sys_text = (
        "You are an expert systems engineer and precise long-context assistant. "
        "Follow exact facts from the provided repository and memos. Never fabricate values."
    )
    tools_json = json.dumps(TOOLS_SPEC, ensure_ascii=False, separators=(",", ":"))
    settings_json = json.dumps({"reasoning_effort": reasoning_effort}, separators=(",", ":"))

    header_ids = (
        [1, 17] + tok.encode(sys_text, parse_special=False) + [18]
        + [5] + tok.encode(tools_json, parse_special=False) + [6]
        + [36] + tok.encode(settings_json, parse_special=False) + [37]
        + [3]
        + tok.encode("Below is a long multi-file codebase and engineering memo bundle. Read carefully.\n", parse_special=False)
    )
    body_budget = prefix_len - len(header_ids)
    needle_toks = [(n["depth"], tok.encode(n["text"], parse_special=False)) for n in NEEDLES]
    needle_total = sum(len(x[1]) for x in needle_toks)
    hay_budget = body_budget - needle_total
    assert hay_budget > 4096

    # Partition haystack_ids into 5 slices around the 4 needles so needles land near 10/35/65/88% of prefix_len
    depths = [n["depth"] for n in NEEDLES]
    body: list[int] = []
    prev_cut = 0
    for idx, (d, ntok) in enumerate(needle_toks):
        cut = int(hay_budget * d)
        cut = max(prev_cut, min(hay_budget, cut))
        body.extend(haystack_ids[prev_cut:cut])
        body.extend(ntok)
        prev_cut = cut
    body.extend(haystack_ids[prev_cut:hay_budget])

    full = header_ids + body
    assert len(full) == prefix_len, f"Expected {prefix_len}, got {len(full)}"
    return full


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Tekken v15 tokenizer...", flush=True)
    tok = nt.load_hf(TOK_JSON)
    print(f"Tokenizer loaded: vocab={len(tok.tokens)}", flush=True)

    print("Tokenizing real codebase haystack (520K tokens)...", flush=True)
    hay = build_raw_haystack_ids(tok, 520_000)
    print(f"Haystack ready: {len(hay)} tokens", flush=True)

    # 1. Pure continuous 512K stream for incremental speed/VRAM curve (4K -> 32K -> 128K -> 256K -> 496K)
    stream_header = (
        [1, 17] + tok.encode("You are a helpful coding assistant.", parse_special=False) + [18]
        + [36] + tok.encode('{"reasoning_effort":"low"}', separators=(",", ":"), parse_special=False) + [37]
        + [3]
    ) if False else (
        [1, 17] + tok.encode("You are a helpful coding assistant.", parse_special=False) + [18]
        + [36] + tok.encode('{"reasoning_effort":"low"}', parse_special=False) + [37]
        + [3]
    )
    speed_stream = (stream_header + hay)[:507_904]  # 496K = 124 * 4096
    speed_suffix = tok.encode("\n\nSummarize the main architectural components seen above in 3 bullet points.", parse_special=False) + [4]

    # 2. Quality suites at 32K, 128K, 256K, 480K (exact 4096 multiples for 100% prefix-cache RESUME)
    q_suffixes = []
    for q in QUESTIONS:
        s_ids = tok.encode(q["prompt"], parse_special=False) + [4]
        q_suffixes.append({
            "id": q["id"],
            "max_new": q["max_new"],
            "suffix_ids": s_ids,
            "must_contain": q.get("must_contain"),
            "expect_tool": q.get("expect_tool"),
        })

    # Save binary/json compactly
    speed_path = OUT_DIR / "fixture_speed_496k.json"
    speed_path.write_text(json.dumps({
        "stream_ids": speed_stream,
        "suffix_ids": speed_suffix,
    }), encoding="utf-8")
    print(f"Wrote {speed_path} ({speed_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    for label, plen in [("32k", 32768), ("128k", 131072), ("256k", 262144), ("480k", 491520)]:
        pref = build_prefix_with_needles(tok, hay, plen, reasoning_effort="low")
        p = OUT_DIR / f"fixture_qual_{label}.json"
        p.write_text(json.dumps({
            "label": label,
            "prefix_len": plen,
            "prefix_ids": pref,
            "questions": q_suffixes,
        }), encoding="utf-8")
        print(f"Wrote {p} (prefix={plen}, {p.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
