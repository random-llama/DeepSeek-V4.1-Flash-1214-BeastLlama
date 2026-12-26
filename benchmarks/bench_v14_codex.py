#!/usr/bin/env python3
"""Codex-compliant short-prompt C4/C8 smoothness + exact byte-parity harness via httpx (no text logged)."""
import argparse
import asyncio
import hashlib
import json
import math
import time
import httpx

MODEL = "BeastLlama-dsv41-1214"

DRAFT_TEMPLATES = [
    ("d127", "Write a clean Python helper module with type hints and docstrings that parses a CSV ledger of recurring cloud bills, normalizes currency codes to uppercase ISO tags, skips malformed comment lines starting with a hash, groups monthly totals by service owner, sorts each owner bucket from largest to smallest expense, computes running cumulative percentages, and returns a concise JSON-serializable summary dictionary with an explicit anomaly flag for any month exceeding twice the trailing average. Explain the edge cases briefly before emitting the code. Ref tag {tag}. Keep the explanation clear, practical, and well structured."),
    ("d141", "Design a small PostgreSQL schema and accompanying SQL query set for tracking multi-region warehouse shipments across origin hubs, transit carriers, cold-chain temperature alerts, customs hold events, and final delivery signatures. Include primary keys, foreign keys, sensible composite indexes for querying delayed pallets by carrier and date window, and a read-only CTE query that lists every shipment currently stalled longer than twenty-four hours along with its latest checkpoint, elapsed hours, and responsible escalation team. Also mention one indexing tradeoff regarding write amplification during high-volume sensor ingestion and how partitioning by month helps retention. Ref tag {tag}."),
    ("d156", "Draft an engineering incident postmortem template tailored to a local two-node distributed inference cluster running over direct RoCEv2 Ethernet. Include concise sections for executive summary, customer-visible latency impact, timeline with UTC timestamps, root cause distinguishing scheduler starvation from memory compaction stalls, contributing factors, immediate mitigations that are safe to roll back, permanent fixes with objective exit tests, monitoring alerts to add, and explicit action owners with target dates. Then fill out the template with a realistic fictional example involving concurrent streaming stalls during uncached short prompt admission so developers can see the exact level of specificity expected without writing vague fluff or blame. Ref tag {tag}."),
    ("d161", "Compare three practical strategies for backing up a four-hundred-gigabyte directory of immutable model weight shards alongside a small mutable directory of configuration files, scripts, and daily benchmark receipts across two NVMe workstations and one off-site archival drive. Evaluate checksum verification overhead, incremental snapshot behavior, accidental deletion recovery, bandwidth saturation over ten-gigabit Ethernet, restore time objectives after a single NVMe failure, and operational complexity for a solo developer. Present a clear recommendation balancing durability and simplicity, including exact criteria for when to re-hash cold archives versus trusting filesystem metadata and one checklist of monthly restore drills. Provide structured bullet points with short concrete numbers and clear tradeoffs throughout. Ref tag {tag}."),
]

SHORT_ANSWER_PROMPTS = [
    "Answer in one short sentence with no preamble: what is 17 + 25? Ref CODEX-ANS-0.",
    "Answer in one short word with no punctuation: what color is a clear daytime sky? Ref CODEX-ANS-1.",
]

SHORT_REASONING_PROMPTS = [
    "Think briefly, then answer with only the final integer: a train travels 60 miles in 1.5 hours; what is its average speed in mph? Ref CODEX-RSN-0.",
    "Think briefly, then give one short sentence: if all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Ref CODEX-RSN-1.",
]

ADV_WORDS = [
    "quartz", "velvet", "cobalt", "fjord", "mantis", "ember", "spindle", "cairn",
    "basalt", "lichen", "tundra", "harbor", "belfry", "saffron", "myrtle", "glacier",
    "anvil", "corbel", "gambit", "keel", "loam", "nectar", "ochre", "plinth",
    "quiver", "rattan", "sorrel", "talon", "umber", "wattle", "zephyr", "briar",
    "chert", "dowel", "flume", "gorse", "hummock", "isthmus", "juniper", "knoll",
]


def make_adv_prompt(idx: int, tag: str) -> str:
    pick = [ADV_WORDS[(idx * 17 + k * 13 + (k * k) * 3) % len(ADV_WORDS)] for k in range(32)]
    return (
        f"Map each token below to an unrelated concept, compute pairwise letter overlap, "
        f"reverse odd items, and explain why pattern prediction breaks: "
        f"{' '.join(pick)}. Numbered table. Ref {tag}."
    )


def make_draft_prompt(idx: int, tag: str) -> str:
    _, tmpl = DRAFT_TEMPLATES[idx % len(DRAFT_TEMPLATES)]
    return tmpl.format(tag=tag)


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    return s[int(k)] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


EMPTY_SHA256 = sha_bytes(b"")
EXPECTED_C1_LABELS = (
    "c1_answer_0",
    "c1_answer_1",
    "c1_reasoning_0",
    "c1_reasoning_1",
    "c1_draft_0",
    "c1_draft_1",
    "c1_draft_2",
    "c1_draft_3",
)
EXPECTED_C8_LABELS = tuple(f"c8_stag_{i}" for i in range(8))
EXPECTED_PARITY_LABELS = EXPECTED_C1_LABELS + EXPECTED_C8_LABELS
SHORT_ANSWER_LABELS = frozenset(f"c1_answer_{i}" for i in range(len(SHORT_ANSWER_PROMPTS)))
_HEX_CHARS = frozenset("0123456789abcdef")
_COMPARE_FIELDS = (
    "request_sha",
    "reasoning_sha",
    "reasoning_bytes",
    "answer_sha",
    "answer_bytes",
    "finish_reason",
    "usage",
)


def _is_nonneg_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_pos_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_sha256(val) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in _HEX_CHARS for c in val)


def canonical_request_bytes(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def valid_usage(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    if not _is_nonneg_int(obj.get("prompt_tokens")):
        return False
    if not _is_nonneg_int(obj.get("completion_tokens")):
        return False
    if "total_tokens" in obj and obj["total_tokens"] is not None and not _is_nonneg_int(obj["total_tokens"]):
        return False
    ptd = obj.get("prompt_tokens_details")
    if ptd is not None:
        if not isinstance(ptd, dict):
            return False
        if "cached_tokens" in ptd and ptd["cached_tokens"] is not None and not _is_nonneg_int(ptd["cached_tokens"]):
            return False
    return True


async def one_stream(
    client,
    url,
    req_id,
    prompt,
    max_tokens,
    temp,
    top_p,
    deadline=None,
    keep_parity=False,
    enable_thinking=None,
    clock=time.monotonic,
):
    t_send = clock()
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    request_body = canonical_request_bytes(payload)
    request_sha = sha_bytes(request_body)

    first_vis = None
    last_vis = None
    gaps_vis = []
    first_ans = None
    last_ans = None
    gaps_ans = []
    empty_deltas = 0
    keepalives = 0
    finish_reason = None
    usage = None
    err = None
    window_cut = False
    saw_done = False
    saw_data = False
    r_bytes = 0
    c_bytes = 0
    big_gaps = []
    r_buf = bytearray() if keep_parity else None
    c_buf = bytearray() if keep_parity else None
    prev_kind = "none"

    try:
        async with client.stream(
            "POST",
            url,
            content=request_body,
            headers={"Content-Type": "application/json"},
        ) as resp:
            if resp.status_code != 200:
                err = f"http_{resp.status_code}"
            else:
                async for line in resp.aiter_lines():
                    now = clock()
                    if not saw_done and deadline is not None and now > deadline:
                        window_cut = True
                        break
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith(":"):
                        keepalives += 1
                        continue
                    if s.startswith("event:"):
                        ev_name = s[6:].strip().lower()
                        if ev_name == "error":
                            err = "sse_error"
                            break
                        continue
                    if s.startswith("id:") or s.startswith("retry:"):
                        continue
                    if not s.startswith("data:"):
                        err = "malformed_sse"
                        break
                    saw_data = True
                    data = s[5:].strip()
                    if saw_done:
                        err = "data_after_done"
                        break
                    if data == "[DONE]":
                        saw_done = True
                        continue
                    try:
                        obj = json.loads(data)
                    except Exception:
                        err = "malformed_json"
                        break
                    if not isinstance(obj, dict):
                        err = "malformed_json"
                        break
                    if "error" in obj and obj["error"] is not None:
                        err = "sse_error"
                        break
                    if "usage" in obj and obj["usage"] is not None:
                        if not valid_usage(obj["usage"]):
                            err = "invalid_usage"
                            break
                        usage = obj["usage"]
                    choices = obj.get("choices")
                    if choices is not None:
                        if not isinstance(choices, list):
                            err = "malformed_json"
                            break
                        if choices:
                            ch0 = choices[0]
                            if not isinstance(ch0, dict):
                                err = "malformed_json"
                                break
                            fr = ch0.get("finish_reason")
                            if fr is not None:
                                if not isinstance(fr, str) or not fr:
                                    err = "invalid_finish"
                                    break
                                if fr.lower() == "error":
                                    err = "finish_error"
                                    break
                                finish_reason = fr
                            delta = ch0.get("delta")
                            if delta is not None:
                                if not isinstance(delta, dict):
                                    err = "malformed_json"
                                    break
                                r_txt = delta.get("reasoning_content")
                                c_txt = delta.get("content")
                                if r_txt is not None and not isinstance(r_txt, str):
                                    err = "malformed_json"
                                    break
                                if c_txt is not None and not isinstance(c_txt, str):
                                    err = "malformed_json"
                                    break
                                r_txt = r_txt or ""
                                c_txt = c_txt or ""
                                if r_txt:
                                    rb = r_txt.encode("utf-8")
                                    r_bytes += len(rb)
                                    if keep_parity:
                                        r_buf.extend(rb)
                                if c_txt:
                                    cb = c_txt.encode("utf-8")
                                    c_bytes += len(cb)
                                    if keep_parity:
                                        c_buf.extend(cb)
                                if r_txt or c_txt:
                                    kind = "r" if r_txt else "c"
                                    if first_vis is None:
                                        first_vis = now
                                    else:
                                        dt = (now - last_vis) * 1000.0
                                        gaps_vis.append(dt)
                                        if dt >= 190.0:
                                            big_gaps.append((round((now - t_send) * 1000.0, 1), round(dt, 1), kind, prev_kind))
                                    last_vis = now
                                    prev_kind = kind
                                else:
                                    empty_deltas += 1
                                    prev_kind = "empty"
                                if c_txt.strip():
                                    if first_ans is None:
                                        first_ans = now
                                    else:
                                        gaps_ans.append((now - last_ans) * 1000.0)
                                    last_ans = now
    except asyncio.CancelledError:
        return None
    except Exception as e:
        err = type(e).__name__

    # Fail-closed completion validation (only when not cleanly cut by the fixed window deadline).
    if err is None and not window_cut:
        if not saw_data:
            err = "empty_body"
        elif not saw_done:
            err = "missing_done"
        elif finish_reason is None:
            err = "missing_finish"
        elif usage is None:
            err = "missing_usage"
        elif (r_bytes + c_bytes) == 0:
            err = "empty_visible"
        elif usage["prompt_tokens"] <= 0 or usage["completion_tokens"] <= 0:
            err = "invalid_usage"

    ok = (err is None and not window_cut)
    res = {
        "req_id": req_id,
        "request_sha": request_sha,
        "ok": ok,
        "window_cut": window_cut,
        "err": err,
        "saw_done": saw_done,
        "ttft_ms": (first_vis - t_send) * 1000.0 if first_vis is not None else None,
        "gaps_vis": gaps_vis,
        "has_answer": first_ans is not None,
        "answer_ttft_ms": (first_ans - t_send) * 1000.0 if first_ans is not None else None,
        "answer_gaps_ms": gaps_ans,
        "answer_gaps_ge250": sum(1 for g in gaps_ans if g >= 250.0),
        "big_gaps": big_gaps,
        "empty_deltas": empty_deltas,
        "keepalives": keepalives,
        "finish_reason": finish_reason,
        "usage": usage,
        "reasoning_bytes": r_bytes,
        "answer_bytes": c_bytes,
    }
    if keep_parity:
        res["reasoning_sha"] = sha_bytes(bytes(r_buf))
        res["answer_sha"] = sha_bytes(bytes(c_buf))
    return res


def summarize_answer_group(reqs):
    attfts = [r["answer_ttft_ms"] for r in reqs if r["answer_ttft_ms"] is not None]
    agaps = [g for r in reqs for g in r["answer_gaps_ms"]]
    with_answer = len(attfts)
    return {
        "requests": len(reqs),
        "with_answer": with_answer,
        "no_answer": len(reqs) - with_answer,
        "answer_ttft_p50_ms": round(pct(attfts, 50), 1) if attfts else None,
        "answer_ttft_p95_ms": round(pct(attfts, 95), 1) if attfts else None,
        "answer_ttft_max_ms": round(max(attfts), 1) if attfts else None,
        "answer_gap_p50_ms": round(pct(agaps, 50), 1) if agaps else None,
        "answer_gap_p95_ms": round(pct(agaps, 95), 1) if agaps else None,
        "answer_gap_p99_ms": round(pct(agaps, 99), 1) if agaps else None,
        "answer_gap_max_ms": round(max(agaps), 1) if agaps else None,
        "answer_gaps_ge250": sum(1 for g in agaps if g >= 250.0),
    }


def summarize_window(results, workload, conc, rep, window_s):
    done = [r for r in results if r["ok"]]
    cuts = [r for r in results if r["window_cut"]]
    errs = [r for r in results if r["err"] is not None]
    all_vis = [g for r in results for g in r["gaps_vis"]]
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    toks = sum(int(r["usage"]["completion_tokens"]) for r in done)
    p_toks = [int(r["usage"]["prompt_tokens"]) for r in done]
    cached_nz = sum(1 for r in done if int((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0) > 0)
    big = sorted([(r["req_id"], *bg) for r in results for bg in r["big_gaps"]], key=lambda x: -x[2])
    return {
        "workload": workload,
        "concurrency": conc,
        "repeat": rep,
        "requests_ok": len(done),
        "requests_cut": len(cuts),
        "requests_err": len(errs),
        "err_codes": sorted({r["err"] for r in errs}),
        "cached_nonzero": cached_nz,
        "prompt_min": min(p_toks, default=0),
        "prompt_max": max(p_toks, default=0),
        "completed_tokens": toks,
        "completed_tok_s": round(toks / window_s, 2),
        "throughput_basis": "completed requests only; excludes in-flight tokens from window_cut requests",
        "ttft_p50_ms": round(pct(ttfts, 50), 1) if ttfts else None,
        "ttft_p95_ms": round(pct(ttfts, 95), 1) if ttfts else None,
        "ttft_max_ms": round(max(ttfts), 1) if ttfts else None,
        "itl_p50_ms": round(pct(all_vis, 50), 1) if all_vis else None,
        "itl_p95_ms": round(pct(all_vis, 95), 1) if all_vis else None,
        "itl_p99_ms": round(pct(all_vis, 99), 1) if all_vis else None,
        "itl_max_ms": round(max(all_vis), 1) if all_vis else None,
        "gaps_ge150": sum(1 for g in all_vis if g >= 150.0),
        "gaps_ge250": sum(1 for g in all_vis if g >= 250.0),
        "gaps_ge300": sum(1 for g in all_vis if g >= 300.0),
        "gaps_ge400": sum(1 for g in all_vis if g >= 400.0),
        "empty_deltas": sum(r["empty_deltas"] for r in results),
        "top_big_gaps": big[:8],
        "answer_completed": summarize_answer_group(done),
        "answer_cut": summarize_answer_group(cuts),
    }


async def run_window(url, workload, conc, rep, window_s):
    deadline = time.monotonic() + window_s
    seq = 0
    results = []
    limits = httpx.Limits(max_connections=conc + 4, max_keepalive_connections=conc + 4)
    timeout = httpx.Timeout(120.0, connect=10.0)
    async with httpx.AsyncClient(limits=limits, timeout=timeout, trust_env=False) as client:
        async def worker():
            nonlocal seq
            while time.monotonic() < deadline:
                idx = seq
                seq += 1
                # Identical prompt tags across ALL compared arms (fresh container = empty cache).
                tag = f"CODEX-{workload}-c{conc}-r{rep}-{idx}"
                prompt = make_draft_prompt(idx, tag) if workload == "draftable" else make_adv_prompt(idx, tag)
                res = await one_stream(client, url, idx, prompt, 512, 1.0, 0.95, deadline=deadline)
                if res is not None:
                    results.append(res)
        await asyncio.gather(*[worker() for _ in range(conc)])

    summary = summarize_window(results, workload, conc, rep, window_s)
    print(json.dumps(summary), flush=True)
    return summary


def parity_entry(label, r):
    return {
        "label": label,
        "request_sha": r["request_sha"],
        "ok": r["ok"],
        "window_cut": r["window_cut"],
        "err": r["err"],
        "has_answer": r["has_answer"],
        "answer_ttft_ms": r["answer_ttft_ms"],
        "answer_gaps_ge250": r["answer_gaps_ge250"],
        "reasoning_sha": r["reasoning_sha"],
        "reasoning_bytes": r["reasoning_bytes"],
        "answer_sha": r["answer_sha"],
        "answer_bytes": r["answer_bytes"],
        "finish_reason": r["finish_reason"],
        "usage": r["usage"],
    }


def _channel_cov(entries):
    return {
        "total": len(entries),
        "ok": sum(1 for e in entries if e["ok"]),
        "reasoning_covered": sum(1 for e in entries if e["ok"] and e["reasoning_bytes"] > 0),
        "answer_covered": sum(1 for e in entries if e["ok"] and e["has_answer"]),
        "both_covered": sum(1 for e in entries if e["ok"] and e["reasoning_bytes"] > 0 and e["has_answer"]),
    }


def _validate_parity_side(doc, side):
    errors = []
    if not isinstance(doc, dict):
        return {}, [f"{side}: root must be an object"]
    parity = doc.get("parity")
    if not isinstance(parity, dict):
        return {}, [f"{side}: missing parity object"]
    if parity.get("collection_ok") is not True:
        errors.append(f"{side}: collection_ok is not true")
    failures = parity.get("failures")
    if not isinstance(failures, list):
        errors.append(f"{side}: failures must be a list")
    elif failures:
        errors.append(f"{side}: failures non-empty ({len(failures)})")

    c1_rows = parity.get("c1")
    c8_rows = parity.get("c8_staggered")
    if not isinstance(c1_rows, list):
        errors.append(f"{side}: parity.c1 must be a list")
        c1_rows = []
    if not isinstance(c8_rows, list):
        errors.append(f"{side}: parity.c8_staggered must be a list")
        c8_rows = []

    entries = {}
    seen_labels = set()
    c1_r_cov = 0
    c1_a_cov = 0
    c8_r_cov = 0
    expected_c1 = set(EXPECTED_C1_LABELS)
    expected_c8 = set(EXPECTED_C8_LABELS)
    expected_all = set(EXPECTED_PARITY_LABELS)

    for section, rows, allowed in (
        ("c1", c1_rows, expected_c1),
        ("c8_staggered", c8_rows, expected_c8),
    ):
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"{side}.{section}[{idx}]: row must be an object")
                continue
            label = row.get("label")
            if not isinstance(label, str) or not label:
                errors.append(f"{side}.{section}[{idx}]: invalid label")
                continue
            if label in seen_labels:
                errors.append(f"{side}.{section}: duplicate label {label}")
                continue
            seen_labels.add(label)
            if label not in allowed:
                if label in expected_all:
                    errors.append(f"{side}.{section}: label {label} in wrong section")
                else:
                    errors.append(f"{side}.{section}: unexpected label {label}")
                continue

            row_errs = []
            if row.get("ok") is not True:
                row_errs.append("ok is not true")
            if row.get("window_cut") is not False:
                row_errs.append("window_cut is not false")
            if row.get("err") is not None:
                row_errs.append(f"err={row.get('err')}")
            for sha_key in ("request_sha", "reasoning_sha", "answer_sha"):
                if not _is_sha256(row.get(sha_key)):
                    row_errs.append(f"invalid {sha_key}")
            r_bytes = row.get("reasoning_bytes")
            c_bytes = row.get("answer_bytes")
            if not _is_nonneg_int(r_bytes):
                row_errs.append("invalid reasoning_bytes")
            if not _is_nonneg_int(c_bytes):
                row_errs.append("invalid answer_bytes")
            if _is_nonneg_int(r_bytes) and _is_nonneg_int(c_bytes):
                if r_bytes + c_bytes <= 0:
                    row_errs.append("empty visible bytes")
                if _is_sha256(row.get("reasoning_sha")) and (r_bytes == 0) != (row["reasoning_sha"] == EMPTY_SHA256):
                    row_errs.append("reasoning empty/sha mismatch")
                if _is_sha256(row.get("answer_sha")) and (c_bytes == 0) != (row["answer_sha"] == EMPTY_SHA256):
                    row_errs.append("answer empty/sha mismatch")
            fr = row.get("finish_reason")
            if not isinstance(fr, str) or not fr or fr.lower() == "error":
                row_errs.append("invalid finish_reason")
            has_ans = row.get("has_answer")
            ans_ttft = row.get("answer_ttft_ms")
            ans_ge250 = row.get("answer_gaps_ge250")
            if not isinstance(has_ans, bool):
                row_errs.append("invalid has_answer")
            else:
                if has_ans and (not _is_nonneg_int(c_bytes) or c_bytes <= 0):
                    row_errs.append("has_answer without answer_bytes")
                if has_ans:
                    if not isinstance(ans_ttft, (int, float)) or isinstance(ans_ttft, bool) or not math.isfinite(ans_ttft) or ans_ttft < 0:
                        row_errs.append("invalid answer_ttft_ms")
                elif ans_ttft is not None:
                    row_errs.append("answer_ttft_ms set without answer")
            if not _is_nonneg_int(ans_ge250):
                row_errs.append("invalid answer_gaps_ge250")
            elif has_ans is False and ans_ge250 != 0:
                row_errs.append("answer_gaps_ge250 nonzero without answer")
            if label in SHORT_ANSWER_LABELS:
                if has_ans is not True:
                    row_errs.append("blank_answer")
                if isinstance(fr, str) and fr and fr.lower() != "error" and fr != "stop":
                    row_errs.append(f"non_stop_finish:{fr}")
            usage = row.get("usage")
            if not valid_usage(usage) or not _is_pos_int(usage["prompt_tokens"]) or not _is_pos_int(usage["completion_tokens"]):
                row_errs.append("invalid usage")

            if row_errs:
                errors.append(f"{side}.{label}: " + "; ".join(row_errs))
                continue

            entries[label] = row
            if section == "c1":
                if r_bytes > 0:
                    c1_r_cov += 1
                if has_ans:
                    c1_a_cov += 1
            else:
                if r_bytes > 0:
                    c8_r_cov += 1

    missing = [lbl for lbl in EXPECTED_PARITY_LABELS if lbl not in seen_labels]
    for lbl in missing:
        errors.append(f"{side}: missing label {lbl}")
    if c1_r_cov < 1:
        errors.append(f"{side}: c1 reasoning coverage is 0")
    if c1_a_cov < 1:
        errors.append(f"{side}: c1 answer coverage is 0")
    if c8_r_cov < 1:
        errors.append(f"{side}: c8_staggered reasoning coverage is 0")
    return entries, errors


def compare_parity_runs(baseline_doc, candidate_doc):
    base_entries, base_errors = _validate_parity_side(baseline_doc, "baseline")
    cand_entries, cand_errors = _validate_parity_side(candidate_doc, "candidate")
    errors = base_errors + cand_errors
    mismatches = []
    compared = 0
    matched = 0
    for label in EXPECTED_PARITY_LABELS:
        if label not in base_entries or label not in cand_entries:
            continue
        compared += 1
        b = base_entries[label]
        c = cand_entries[label]
        diffs = []
        for field in _COMPARE_FIELDS:
            bv = b.get(field)
            cv = c.get(field)
            if field == "usage":
                if json.dumps(bv, sort_keys=True, separators=(",", ":")) != json.dumps(cv, sort_keys=True, separators=(",", ":")):
                    diffs.append(field)
            elif bv != cv:
                diffs.append(field)
        if diffs:
            mismatches.append({"label": label, "fields": diffs})
        else:
            matched += 1
    expected_n = len(EXPECTED_PARITY_LABELS)
    ok = (len(errors) == 0 and len(mismatches) == 0 and compared == expected_n and matched == expected_n)
    return {
        "cross_run_parity_ok": ok,
        "expected_labels": expected_n,
        "compared_labels": compared,
        "matched_labels": matched,
        "errors": errors,
        "mismatches": mismatches,
    }


def compare_parity_files(baseline_path, candidate_path):
    docs = []
    errors = []
    for side, path in (("baseline", baseline_path), ("candidate", candidate_path)):
        try:
            with open(path, "r", encoding="utf-8") as f:
                docs.append(json.load(f))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
            errors.append(f"{side}: cannot load {path}: {type(e).__name__}: {e}")
            docs.append(None)
    if errors:
        return {
            "cross_run_parity_ok": False,
            "expected_labels": len(EXPECTED_PARITY_LABELS),
            "compared_labels": 0,
            "matched_labels": 0,
            "errors": errors,
            "mismatches": [],
        }
    return compare_parity_runs(docs[0], docs[1])


async def run_parity(url, client=None, stagger_s: float = 0.25, clock=time.monotonic):
    own_client = client is None
    if own_client:
        limits = httpx.Limits(max_connections=12, max_keepalive_connections=12)
        timeout = httpx.Timeout(120.0, connect=10.0)
        client = httpx.AsyncClient(limits=limits, timeout=timeout, trust_env=False)
    try:
        c1_entries = []
        # Short greedy answer-only cases (enable_thinking=False -> expect nonblank content + stop).
        for i, p in enumerate(SHORT_ANSWER_PROMPTS):
            r = await one_stream(client, url, f"ans-{i}", p, 64, 0.0, 1.0, keep_parity=True, enable_thinking=False, clock=clock)
            c1_entries.append(parity_entry(f"c1_answer_{i}", r))
        # Short greedy reasoning+answer cases (enable_thinking=True -> expect reasoning bytes > 0, ideally both).
        for i, p in enumerate(SHORT_REASONING_PROMPTS):
            r = await one_stream(client, url, f"rsn-{i}", p, 512, 0.0, 1.0, keep_parity=True, enable_thinking=True, clock=clock)
            c1_entries.append(parity_entry(f"c1_reasoning_{i}", r))
        # Draft-template C1 greedy cases.
        prompts = [make_draft_prompt(i, f"CODEX-PAR-{i}") for i in range(4)] + [make_adv_prompt(i, f"CODEX-PAR-A{i}") for i in range(4)]
        for i in range(4):
            r = await one_stream(client, url, f"dr-{i}", prompts[i], 256, 0.0, 1.0, keep_parity=True, enable_thinking=True, clock=clock)
            c1_entries.append(parity_entry(f"c1_draft_{i}", r))
        # Staggered C8 greedy (fixed arrival stagger, identical prompt tags across arms).
        async def delayed(i):
            if stagger_s > 0:
                await asyncio.sleep(i * stagger_s)
            r = await one_stream(client, url, f"c8-{i}", prompts[i] + " C8", 128, 0.0, 1.0, keep_parity=True, enable_thinking=True, clock=clock)
            return parity_entry(f"c8_stag_{i}", r)
        c8_entries = await asyncio.gather(*[delayed(i) for i in range(8)])
    finally:
        if own_client:
            await client.aclose()

    c1_cov = _channel_cov(c1_entries)
    c8_cov = _channel_cov(c8_entries)
    failures = []
    for e in c1_entries + c8_entries:
        if not e["ok"]:
            failures.append({"label": e["label"], "err": e["err"], "window_cut": e["window_cut"], "finish_reason": e["finish_reason"]})
        elif e["label"] in SHORT_ANSWER_LABELS:
            if not e["has_answer"]:
                failures.append({"label": e["label"], "err": "blank_answer", "window_cut": e["window_cut"], "finish_reason": e["finish_reason"]})
            elif e["finish_reason"] != "stop":
                failures.append({"label": e["label"], "err": f"non_stop_finish:{e['finish_reason']}", "window_cut": e["window_cut"], "finish_reason": e["finish_reason"]})
    # Single-run collection check only; cross-run parity requires compare_parity_runs / --compare.
    collection_ok = (
        len(failures) == 0
        and c1_cov["reasoning_covered"] >= 1
        and c1_cov["answer_covered"] >= 1
        and c8_cov["reasoning_covered"] >= 1
    )
    out = {
        "collection_ok": collection_ok,
        "coverage": {
            "c1": c1_cov,
            "c8_staggered": c8_cov,
            "reasoning_covered_total": c1_cov["reasoning_covered"] + c8_cov["reasoning_covered"],
            "answer_covered_total": c1_cov["answer_covered"] + c8_cov["answer_covered"],
        },
        "failures": failures,
        "c1": c1_entries,
        "c8_staggered": c8_entries,
    }
    print("COLLECTION:", json.dumps(out), flush=True)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--url", default="http://127.0.0.1:8899/v1/chat/completions")
    ap.add_argument("--out")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--window", type=float, default=45.0)
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"))
    args = ap.parse_args()

    if args.compare:
        res = compare_parity_files(args.compare[0], args.compare[1])
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2), flush=True)
        raise SystemExit(0 if res["cross_run_parity_ok"] else 2)

    if not args.arm or not args.out:
        ap.error("--arm and --out are required unless --compare is used")

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0), trust_env=False) as client:
        warm = await one_stream(client, args.url, -1, make_draft_prompt(0, "CODEX-WARMUP-0"), 64, 1.0, 0.95)
    if not warm or not warm["ok"]:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"arm": args.arm, "url": args.url, "warmup_ok": False, "warmup": warm}, f, indent=2)
        raise SystemExit(2)
    await asyncio.sleep(1.0)

    parity = await run_parity(args.url)
    if args.parity_only:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"arm": args.arm, "url": args.url, "parity": parity}, f, indent=2)
        if not parity["collection_ok"]:
            raise SystemExit(2)
        return
    if not parity["collection_ok"]:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"arm": args.arm, "url": args.url, "parity": parity, "rows": []}, f, indent=2)
        raise SystemExit(2)
    await asyncio.sleep(1.0)

    rows = []
    for rep in range(1, args.repeats + 1):
        for workload, conc in (("draftable", 4), ("draftable", 8), ("adversarial", 8)):
            rows.append(await run_window(args.url, workload, conc, rep, args.window))
            await asyncio.sleep(2.0)

    res = {"arm": args.arm, "url": args.url, "parity": parity, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    if any(r["requests_err"] > 0 for r in rows):
        raise SystemExit(3)


if __name__ == "__main__":
    asyncio.run(main())
