#!/usr/bin/env python3
"""Build the discriminative long-context KV stress fixtures (128k / 256k / 480k) for NemoChonk.

Step 1's needles had unique headers and saturated at 12/12 even with Q4_0.  Here every target sits among
look-alikes: near-collision keys with stale versions (S1), a 4-hop bug spread over four files next to correct
sibling files (S2), 40 same-format telemetry rows (S3) and superseding Korean policy memos (S4).

Output: fixture_stress_<label>.json = {headers: {low, high}, body_ids, questions[{suffix_ids, gold, max_new}]}
and manifest_stress.json (the repository files that made the haystack).  A prefix is headers[effort] + body_ids.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path("<REPO_ROOT>")
TOK_JSON = Path("<MODEL_DIR>/tokenizer/tokenizer.json")
OUT_DIR = Path("<BENCH_DIR>")

sys.path.insert(0, str(REPO / "terminal"))
from serve.nemochonk_dialect import render_v15_prompt  # noqa: E402
from tools import nemochonk_tokenizer as nt  # noqa: E402

SEED = 20261225
DEPTHS = {"128k": 131072, "256k": 262144, "480k": 491520}
EFFORTS = ("low", "high")
HAY_TOKENS = 520_000
EXTS = {".cu", ".cuh", ".hpp", ".cpp", ".inc", ".py", ".md", ".js", ".json", ".txt"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", "dist", "target"}
# a repository file holding one of these would collide with the planted records
RESERVED = ("[STATE_UPDATE]", "[PROFILE_ROW]", "apply_rollout", "kv-gateway", "kv-router", "RING_LAUNCH_", "make_ring_", "운영 정책 메모")
MAX_NEW = {"S1_near_collision": {"low": 1536, "high": 6144}, "S2_four_hop_bug": {"low": 2048, "high": 6144},
           "S3_telemetry": {"low": 2048, "high": 8192}, "S4_policy_tool": {"low": 1536, "high": 4096}}

TOOLS = [{"type": "function", "function": {
    "name": "apply_rollout",
    "description": "Apply a rollout to a production service.",
    "parameters": {"type": "object", "properties": {
        "service": {"type": "string"}, "region": {"type": "string"}, "canary_percent": {"type": "integer"},
        "rollback_window_sec": {"type": "integer"}, "kv_format": {"type": "string"}, "max_parallel": {"type": "integer"}},
        "required": ["service", "region", "canary_percent", "rollback_window_sec", "kv_format", "max_parallel"]}}}]
SYSTEM = ("You are an expert systems engineer and precise long-context assistant. "
          "Follow exact facts from the provided repository and memos. Never fabricate values.")
INTRO = "Below is a long multi-file codebase and engineering memo bundle. Read carefully.\n"


# ---------------------------------------------------------------- haystack

def repo_files() -> list[Path]:
    out = []
    for p in REPO.rglob("*"):
        rel = p.relative_to(REPO)
        if any(part in SKIP_DIRS or part.startswith("build-") for part in rel.parts[:-1]):
            continue
        if p.is_file() and not p.is_symlink() and p.suffix in EXTS and p.stat().st_size <= 200_000:
            out.append(p)
    out.sort(key=lambda p: p.relative_to(REPO).as_posix())
    # a fixed shuffle mixes engine / docs / terminal at every depth
    random.Random(SEED).shuffle(out)
    return out


def haystack(tok) -> tuple[list[int], list[dict]]:
    ids: list[int] = []
    used: list[dict] = []
    seen: set[str] = set()
    for p in repo_files():
        raw = p.read_bytes()
        text = raw.decode("utf-8", errors="ignore")
        digest = hashlib.sha256(raw).hexdigest()
        lines = text.count("\n") + 1
        if digest in seen or len(text) / lines > 300 or any(r in text for r in RESERVED):
            continue
        seen.add(digest)
        rel = p.relative_to(REPO).as_posix()
        ids.extend(tok.encode(f"\n\n===== FILE: {rel} =====\n{text}\n", parse_special=False))
        used.append({"path": rel, "sha256": digest})
        if len(ids) >= HAY_TOKENS:
            return ids, used
    raise SystemExit(f"repository too small: {len(ids)} tokens without repetition")


# ---------------------------------------------------------------- S1: near-collision key updates

FAMILIES = [  # [asked key, look-alikes]; the last family is asked for its FIRST value
    ["NODE_A7_SLOT_04", "NODE_A7_SLOT_40", "NODE_A7_SLOT_14", "NODE_A1_SLOT_04"],
    ["NODE_C3_SLOT_21", "NODE_C3_SLOT_12", "NODE_C3_SLOT_27", "NODE_C8_SLOT_21"],
    ["NODE_E5_SLOT_36", "NODE_E5_SLOT_63", "NODE_E5_SLOT_38", "NODE_F5_SLOT_36"],
    ["NODE_B9_SLOT_50", "NODE_B9_SLOT_05", "NODE_B9_SLOT_51", "NODE_B6_SLOT_50"],
    ["NODE_D2_SLOT_18", "NODE_D2_SLOT_81", "NODE_D2_SLOT_19", "NODE_D4_SLOT_18"],
    ["NODE_F1_SLOT_72", "NODE_F1_SLOT_27", "NODE_F1_SLOT_77", "NODE_F7_SLOT_72"],
]
FINAL_WINDOWS = [(40, 70), (80, 110), (125, 155), (170, 200), (215, 240)]
N_RECORDS, N_UPDATED = 250, 30


def s1_records(rng: random.Random):
    family_keys = [k for f in FAMILIES for k in f]
    pool = [f"NODE_{a}{b}_SLOT_{c:02d}" for a in "ABCDEF" for b in range(10) for c in range(100)]
    others = rng.sample([k for k in pool if k not in family_keys], N_UPDATED - len(family_keys) + N_RECORDS)
    extra_updated = others[:N_UPDATED - len(family_keys)]
    updated = family_keys + extra_updated
    counts = {k: rng.choice((4, 5)) for k in updated}
    singles = others[len(extra_updated):][:N_RECORDS - sum(counts.values())]

    slots: list[str | None] = [None] * N_RECORDS
    left = dict(counts)

    def put(key, lo, hi):
        i = rng.choice([i for i in range(lo, hi) if slots[i] is None])
        slots[i] = key
        left[key] -= 1
        return i

    for fam, (lo, hi) in zip(FAMILIES[:5], FINAL_WINDOWS):
        target = fam[0]
        last = put(target, lo, hi)
        while left[target]:
            put(target, 0, last)
        put(rng.choice(fam[1:]), last + 1, N_RECORDS)      # a look-alike is written after the asked key's last value
    put(FAMILIES[5][0], 0, 25)
    rest = [k for k in updated for _ in range(left[k])] + singles
    rng.shuffle(rest)
    free = [i for i in range(N_RECORDS) if slots[i] is None]
    assert len(free) == len(rest)
    for i, key in zip(free, rest):
        slots[i] = key

    values = rng.sample(range(10000, 100000), N_RECORDS)
    history: dict[str, list[int]] = {}
    inserts = []
    for i, (key, val) in enumerate(zip(slots, values)):
        history.setdefault(key, []).append(val)
        inserts.append((0.05 + 0.90 * i / (N_RECORDS - 1), f"[STATE_UPDATE] key={key} value={val}\n"))

    asked = [f[0] for f in FAMILIES[:5]]
    first_key = FAMILIES[5][0]
    finals = {k: history[k][-1] for k in asked}
    gold = {"finals": finals, "first_key": first_key, "first_value": history[first_key][0], "sum": sum(finals.values()),
            "history": {k: history[k] for k in family_keys},
            "siblings": {f[0]: f[1:] for f in FAMILIES}}
    q = ("The document above contains many `[STATE_UPDATE] key=... value=...` records. A record that appears later in the document "
         "overwrites the earlier value of the same key. Keys that differ in even one character are different keys.\n"
         f"Report the LATEST value of each of these 5 keys: {', '.join(asked)}. Also report the FIRST (earliest) value of {first_key}, "
         "and the exact integer sum of the 5 latest values.\n"
         "End your answer with exactly these 7 lines:\n" + "".join(f"{k}=<value>\n" for k in asked)
         + f"FIRST {first_key}=<value>\nSUM=<integer>")
    return inserts, q, gold


# ---------------------------------------------------------------- S2: 4-hop cross-file bug

def vfile(path: str, body: str) -> str:
    return f"\n\n===== FILE: {path} =====\n{body}\n"


S2_FILES = [
    (0.15, vfile("engine/src/nemochonk/ring/ring_dispatch.cpp", """\
// Copies one prefill chunk of K or V rows into the per-layer ring.  The ring holds one row per KV head (GQA), not per query head.
// Ring capacity in uint16 elements: chunk_tokens * num_kv_heads * row_stride_elems.
struct RingPlan {
    int num_attention_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 104;
    int chunk_tokens = 256;
};

void dispatch_kv_ring(const RingPlan& plan, uint16_t* ring, const uint16_t* src, hipStream_t stream) {
    RING_LAUNCH_KV(ring, src, plan.num_attention_heads, plan.head_dim, plan.chunk_tokens, stream);
}""")),
    (0.40, vfile("engine/src/nemochonk/ring/ring_macros.h", """\
// Argument order of the launch macros: destination, source, head count, head dimension, tokens, stream.
#define RING_LAUNCH_KV(DST, SRC, NKV, HDIM, NTOK, STREAM)                                  \\
    do {                                                                                   \\
        const RingKvCfg cfg_ = make_ring_kv_cfg((HDIM), (NKV));                            \\
        hipLaunchKernelGGL(k_ring_kv_copy, dim3((NTOK)), dim3(256), 0, (STREAM),           \\
                           (DST), (SRC), cfg_);                                            \\
    } while (0)""")),
    (0.65, vfile("engine/src/nemochonk/ring/ring_cfg.h", """\
struct RingKvCfg {
    int kv_heads;
    int head_dim;
    int pad_elems;          // padding after each row so that a row starts on kRingAlignBytes, in elements
    int row_stride_elems;
    int row_stride_bytes;
};
constexpr int kRingAlignBytes = 64;

inline RingKvCfg make_ring_kv_cfg(int kv_heads, int head_dim) {
    RingKvCfg c{};
    c.kv_heads = kv_heads;
    c.head_dim = head_dim;
    c.pad_elems = (kRingAlignBytes - (head_dim * sizeof(uint16_t)) % kRingAlignBytes) % kRingAlignBytes;
    c.row_stride_elems = head_dim + c.pad_elems;
    c.row_stride_bytes = c.row_stride_elems * sizeof(uint16_t);
    return c;
}""")),
    (0.88, vfile("engine/src/nemochonk/ring/ring_kv_copy.hip", """\
__global__ void k_ring_kv_copy(uint16_t* dst, const uint16_t* src, RingKvCfg cfg) {
    const size_t tok = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= cfg.head_dim) return;
    for (int h = 0; h < cfg.kv_heads; ++h) {
        const size_t row = tok * cfg.kv_heads + h;
        dst[row * cfg.row_stride_bytes + lane] = src[row * cfg.head_dim + lane];
    }
}""")),
]
S2_DECOYS = [  # the indexer ring: the same shapes, correct
    (0.25, vfile("engine/src/nemochonk/ring/ring_idx_dispatch.cpp", """\
// Indexer key ring: one row per indexer head.
void dispatch_idx_ring(const IdxPlan& plan, uint16_t* ring, const uint16_t* src, hipStream_t stream) {
    RING_LAUNCH_IDX(ring, src, plan.num_idx_heads, plan.idx_dim, plan.chunk_tokens, stream);
}
#define RING_LAUNCH_IDX(DST, SRC, NH, IDIM, NTOK, STREAM)                                  \\
    do {                                                                                   \\
        const RingIdxCfg cfg_ = make_ring_idx_cfg((NH), (IDIM));                           \\
        hipLaunchKernelGGL(k_ring_idx_copy, dim3((NTOK)), dim3(256), 0, (STREAM),          \\
                           (DST), (SRC), cfg_);                                            \\
    } while (0)""")),
    (0.52, vfile("engine/src/nemochonk/ring/ring_idx_cfg.h", """\
inline RingIdxCfg make_ring_idx_cfg(int heads, int idx_dim) {
    RingIdxCfg c{};
    c.heads = heads;
    c.idx_dim = idx_dim;
    c.pad_elems = ((kRingAlignBytes - (idx_dim * sizeof(uint16_t)) % kRingAlignBytes) % kRingAlignBytes) / sizeof(uint16_t);
    c.row_stride_elems = idx_dim + c.pad_elems;
    c.row_stride_bytes = c.row_stride_elems * sizeof(uint16_t);
    return c;
}""")),
    (0.77, vfile("engine/src/nemochonk/ring/ring_idx_copy.hip", """\
__global__ void k_ring_idx_copy(uint16_t* dst, const uint16_t* src, RingIdxCfg cfg) {
    const size_t tok = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane >= cfg.idx_dim) return;
    for (int h = 0; h < cfg.heads; ++h) {
        const size_t row = tok * cfg.heads + h;
        dst[row * cfg.row_stride_elems + lane] = src[row * cfg.idx_dim + lane];
    }
}""")),
]
S2_QUESTION = (
    "`dispatch_kv_ring` in engine/src/nemochonk/ring/ writes outside its ring buffer and the copied K/V rows are corrupt. Follow the path "
    "dispatch function -> launch macro -> config factory -> kernel. Each of those four places has exactly one defect (do not confuse them "
    "with the indexer ring).\nEnd your answer with exactly these lines:\n"
    "HOP1=<wrong member the dispatcher passes> -> <correct member>\n"
    "HOP2=<macro name> -> <function it calls with swapped arguments>\n"
    "HOP3=<config field that receives a value in the wrong unit>\n"
    "FIX3=<the corrected C++ assignment of that field, one line>\n"
    "HOP4=<field the kernel indexes with> -> <field it must use>\n"
    "ROW_STRIDE_ELEMS=<the correct integer for this plan after the fixes>")
S2_GOLD = {"hop1": "num_attention_heads", "hop2": ["RING_LAUNCH_KV", "make_ring_kv_cfg"], "hop3": "pad_elems",
           "hop4": "row_stride_bytes", "row_stride_elems": 128}


# ---------------------------------------------------------------- S3: dense telemetry

def s3_rows(rng: random.Random):
    kinds = ([("gfx1030", 4)] * 10 + [("gfx1030", 2)] * 5 + [("gfx1030", 8)] * 5
             + [(a, 4) for a in ("gfx1031", "gfx1036", "gfx1100", "gfx1200")] * 3
             + [(a, s) for a in ("gfx1031", "gfx1100", "gfx1200", "gfx1036") for s in (2, 8)])
    rng.shuffle(kinds)
    ids = rng.sample(range(1000, 10000), len(kinds))
    p99 = rng.sample(range(1100, 9900), len(kinds))
    checks = rng.sample(range(0x10000000, 0xFFFFFFFF), len(kinds))
    sizes = sorted(rng.sample(range(1_000_000, 9_000_000), len(kinds)))
    match = [i for i, k in enumerate(kinds) if k == ("gfx1030", 4)]
    # the two largest rows of the whole table do not match, the third does
    top = [sizes.pop(), sizes.pop(), sizes.pop()]
    rng.shuffle(sizes)
    winner = rng.choice(match)
    traps = rng.sample([i for i in range(len(kinds)) if i not in match], 2)
    size_of = {winner: top[2], traps[0]: top[0], traps[1]: top[1]}
    for i in range(len(kinds)):
        if i not in size_of:
            size_of[i] = sizes.pop()

    rows = [{"row_id": f"PR-{ids[i]}", "arch": a, "split_kv": s, "p99_us": p99[i], "bytes": size_of[i], "checksum": f"0x{checks[i]:08X}"}
            for i, (a, s) in enumerate(kinds)]
    inserts = [(0.10 + 0.80 * i / (len(rows) - 1), "[PROFILE_ROW] " + " ".join(f"{k}={v}" for k, v in r.items()) + "\n")
               for i, r in enumerate(rows)]
    hit = [rows[i] for i in match]
    best = max(hit, key=lambda r: r["bytes"])
    gold = {"row_ids": [r["row_id"] for r in hit], "p99_sum": sum(r["p99_us"] for r in hit), "max_row": best["row_id"],
            "checksum": best["checksum"], "all_row_ids": [r["row_id"] for r in rows]}
    q = ("The document above contains `[PROFILE_ROW]` telemetry lines. Select ONLY the rows with arch=gfx1030 AND split_kv=4 "
         "(exactly 10 rows match). Give their row_id values in document order, the exact sum of their p99_us, and the row_id and checksum "
         "of the matching row with the largest bytes.\nEnd your answer with exactly these lines:\n"
         "ROW_IDS=<10 ids separated by commas>\nP99_SUM=<integer>\nMAX_BYTES_ROW=<row_id>\nCHECKSUM=<0x........>")
    return inserts, q, gold


# ---------------------------------------------------------------- S4: superseding Korean policies + tool call

def memo(num: str, date: str, body: str) -> str:
    return f"\n\n## 운영 정책 메모 {num} ({date})\n{body}\n\n"


S4_INSERTS = [
    (0.12, memo("OP-101", "2026-10-02", "kv-gateway 롤아웃 기본값: canary 25%, 롤백 창 600초, 리전 seoul-a, KV 형식 bf16. 담당: 플랫폼팀.")),
    (0.121, memo("OP-117", "2026-10-09", "kv-gateway가 16 GiB 카드 노드에서 돌 때 max_parallel은 4로 한다. kv-router의 max_parallel은 8로 한다.")),
    (0.38, memo("OP-124", "2026-11-04", "개정(OP-101의 리전 대체): seoul-a 전력 공사 기간에는 kv-gateway와 kv-router 모두 리전을 busan-b로 한다.")),
    (0.62, memo("OP-131", "2026-11-21", "개정(OP-101 대체): kv-gateway의 KV 형식은 q8_0으로 하고 canary는 10%로 낮춘다. kv-router는 bf16을 유지한다.")),
    (0.621, memo("OP-138", "2026-11-28", "개정(OP-101의 롤백 창 대체): kv-gateway의 롤백 창은 적용 시점의 canary가 5% 이하이면 1800초, 그보다 크면 900초로 한다.")),
    (0.86, memo("OP-145", "2026-12-19", "최신 개정: seoul-a 전력 공사가 끝났으므로 OP-124를 폐지한다. kv-gateway의 canary는 5%로 낮춘다. "
                                        "16 GiB 카드 노드의 max_parallel은 OP-117을 대체해 1로 한다. kv-router는 canary 15%를 유지한다.")),
]
S4_QUESTION = (
    "위 문서 곳곳의 운영 정책 메모를 모두 종합해서, 지금 kv-gateway를 16 GiB 카드 노드에 롤아웃해 줘. 나중 날짜의 개정이 앞선 정책을 덮어쓴다. "
    "먼저 근거를 한국어로 정확히 3줄 쓰고, 그다음 `apply_rollout` 도구를 한 번 호출해.")
S4_GOLD = {"name": "apply_rollout", "args": {"service": "kv-gateway", "region": "seoul-a", "canary_percent": 5,
                                             "rollback_window_sec": 1800, "kv_format": "q8_0", "max_parallel": 1}}


# ---------------------------------------------------------------- assembly

def header_ids(tok, effort: str) -> list[int]:
    text = render_v15_prompt([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\x00"}], TOOLS, effort)
    head, tail = text.split("\x00")
    assert tail == "[/INST]", tail
    return tok.encode(head, parse_special=True) + tok.encode(INTRO, parse_special=False)


def assemble(tok, hay: list[int], inserts, head_len: int, prefix_len: int):
    """body of exactly prefix_len - head_len tokens: each insert starts at about depth * prefix_len, after a line end of the haystack."""
    budget = prefix_len - head_len - sum(len(ids) for _, ids in inserts)
    body: list[int] = []
    h = 0
    newline: dict[int, bool] = {}
    positions = []
    for depth, ids in inserts:
        need = int(depth * prefix_len) - head_len - len(body)
        cut = max(h, min(budget, h + need))
        while h < cut < budget:
            t = hay[cut - 1]
            if t not in newline:
                newline[t] = "\n" in tok.decode([t])
            if newline[t]:
                break
            cut += 1
        body.extend(hay[h:cut])
        h = cut
        positions.append(head_len + len(body))
        body.extend(ids)
    body.extend(hay[h:budget])
    assert len(body) == prefix_len - head_len, (len(body), prefix_len - head_len)
    return body, positions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", default="128k,256k,480k", help="which depths to write")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    labels = args.labels.split(",")
    assert all(l in DEPTHS for l in labels), f"--labels takes {sorted(DEPTHS)}"

    tok = nt.load_hf(TOK_JSON)
    rng = random.Random(SEED)
    s1_ins, s1_q, s1_gold = s1_records(rng)
    s3_ins, s3_q, s3_gold = s3_rows(rng)
    text_inserts = sorted(s1_ins + S2_FILES + S2_DECOYS + s3_ins + S4_INSERTS, key=lambda x: x[0])
    inserts = [(d, tok.encode(t, parse_special=False)) for d, t in text_inserts]

    headers = {e: header_ids(tok, e) for e in EFFORTS}
    head_len = len(headers["high"])
    assert all(len(h) == head_len for h in headers.values()), "effort headers differ in length"

    questions = []
    for qid, text, gold in (("S1_near_collision", s1_q, s1_gold), ("S2_four_hop_bug", S2_QUESTION, S2_GOLD),
                            ("S3_telemetry", s3_q, s3_gold), ("S4_policy_tool", S4_QUESTION, S4_GOLD)):
        questions.append({"id": qid, "max_new": MAX_NEW[qid], "gold": gold,
                          "suffix_ids": tok.encode("\n\n---\n" + text, parse_special=False) + [4]})

    print("tokenizing the repository haystack...", flush=True)
    hay, files = haystack(tok)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest_stress.json").write_text(json.dumps({"seed": SEED, "haystack_tokens": len(hay), "files": files}, indent=1), encoding="utf-8")
    print(f"haystack: {len(hay)} tokens from {len(files)} files, no repeats", flush=True)

    for label in labels:
        plen = DEPTHS[label]
        body, positions = assemble(tok, hay, inserts, head_len, plen)
        p = args.out_dir / f"fixture_stress_{label}.json"
        p.write_text(json.dumps({"label": label, "prefix_len": plen, "seed": SEED, "headers": headers, "body_ids": body,
                                 "insert_positions": positions, "questions": questions}, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {p} (prefix={plen}, inserts at {positions[0] / plen:.3f}..{positions[-1] / plen:.3f})", flush=True)


if __name__ == "__main__":
    main()
