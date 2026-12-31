#!/usr/bin/env python3
"""hp_cmp.py - one client, two engines, the same requests: a long-prompt rate probe for the Thor comparison.

The corpus and the measurement method follow tools/thor/hy4_long_prompt_probe.py (the probe this machine's November
Strata campaign had to use for Hy4, because the standard suite's sampling profile was refused). It is NOT basalt's
community-1 protocol and NOT Strata's standard-v1: prompt lengths are built by characters and are only exact as the
engine reports them back; TTFT is measured to the first streamed content or reasoning chunk; prefill rate is the
engine's own prompt_tokens divided by that TTFT.

    python3 hp_cmp.py --url http://127.0.0.1:8099 --out ~/cmp/strata.json --cells 4k,16k,64k,128k,256k,512k

The optional reasoning_effort field is sent when the engine accepts it; if a cell comes back 400 naming that field,
the client retries the same cell without it and records which shape the engine actually took, so both engines are
asked the same question in the shape each one answers.
"""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request

PARAGRAPH = (
    "Strata runs a 35-billion-parameter mixture of experts on a Jetson AGX Thor, where the CPU and the "
    "GPU share one pool of memory. The engine places the routed experts on the card when there is room "
    "for them and keeps the rest pinned in host memory. The kernel page cache is the biggest single "
    "occupant of the pool, because the model files are read from disk, and the driver counts those "
    "pages as used even though they can be reclaimed. Getting the accounting right is what decides "
    "whether a machine keeps its batch slots or loses them. "
)

SIZES = {"4k": 4000, "16k": 16000, "32k": 32000, "64k": 64000, "128k": 128000, "192k": 192000,
         "256k": 256000, "384k": 384000, "512k": 512000, "768k": 768000}


def prompt_of(approx_tokens, rep=0):
    """The same corpus every time, but a different run of it: a rep-specific lead-in keeps a repeat from being
    answered out of the engine's prefix cache, which would otherwise measure the cache rather than the model."""
    units = max(1, int(approx_tokens * 4 / len(PARAGRAPH)))
    lead = (f"This is reading {rep + 1} of the same corpus. Each reading is numbered so the passages are not the "
            f"same text as any earlier one. ")
    return (lead + PARAGRAPH * units
            + "\n\nAbove all, in one sentence: what decides whether this machine keeps its batch slots?")


def streamed(url, payload, timeout):
    """Returns (ttft_s, total_s, usage, first_to_last_s, chunks). Raises urllib.error.HTTPError upward."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                break
            data = json.loads(body)
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
    return (first - start if first else None), (time.perf_counter() - start), usage, (last - first if first and last else None), chunks


def one(url, text, model, max_tokens, timeout, effort):
    """One request, with the reasoning_effort fallback. Returns (row, note)."""
    variants = [effort, None] if effort else [None]
    for e in variants:
        payload = {"model": model, "temperature": 0, "max_tokens": max_tokens, "stream": True,
                   "stream_options": {"include_usage": True},
                   "messages": [{"role": "user", "content": text}]}
        if e:
            payload["reasoning_effort"] = e
        try:
            ttft, total, usage, span, chunks = streamed(url, payload, timeout)
        except urllib.error.HTTPError as exc:
            why = ""
            try:
                why = exc.read().decode(errors="replace")[:220]
            except Exception:
                pass
            if e and "reasoning" in why.lower():
                continue                              # retry the same request without that field
            return None, f"HTTP {exc.code}: {why}"
        ptok = usage.get("prompt_tokens")
        ctok = usage.get("completion_tokens")
        csrc = "usage" if ctok else "chunks"
        ctok = ctok or chunks
        row = {"prompt_tokens": ptok, "completion_tokens": ctok,
               "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(total, 2),
               "prefill_tps": round(ptok / ttft, 1) if ptok and ttft else None,
               "decode_tps": round(ctok / span, 2) if ctok and span and span > 0 else None,
               "completion_tokens_from": csrc}
        return row, ("reasoning_effort=" + str(e))
    return None, "rejected with and without reasoning_effort"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--cells", default="4k,16k,64k,128k,256k")
    ap.add_argument("--repeats", type=int, default=1, help="repeats of every cell (cells up to 64k get +1)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--reasoning-effort", default="none", help="sent when the engine accepts it (empty to omit)")
    args = ap.parse_args()

    with urllib.request.urlopen(args.url.rstrip("/") + "/v1/models", timeout=30) as r:
        models = json.loads(r.read()).get("data") or []
    model = args.model or (models[0]["id"] if models else "")
    print(f"url={args.url} model={model} cells={args.cells}", flush=True)

    out = {"kind": "long-prompt rate probe (same corpus and method as tools/thor/hy4_long_prompt_probe.py; not a standard protocol)",
           "url": args.url, "model": model, "temperature": 0, "max_tokens": args.max_tokens,
           "reasoning_effort_requested": args.reasoning_effort or None,
           "method": "streamed chat completion; TTFT to the first content or reasoning chunk; prefill t/s = "
                     "engine prompt_tokens / TTFT; decode t/s = completion tokens / (last chunk - first chunk)",
           "cells": []}
    for label in [c.strip().lower() for c in args.cells.split(",")]:
        approx = SIZES[label]
        reps = args.repeats + (1 if approx <= 64000 else 0)
        rows = []
        for rep in range(reps):
            row, note = one(args.url, prompt_of(approx, rep), model, args.max_tokens, args.timeout,
                                 args.reasoning_effort or None)
            if row is None:
                out["cells"].append({"cell": label, "requested_prompt_tokens": approx, "error": note})
                print(f"  {label:>6} rep{rep}: ERROR {note[:150]}", flush=True)
                continue
            out.setdefault("request_shape", note)
            rows.append(dict(row, rep=rep))
            print(f"  {label:>6} rep{rep}: {row['prompt_tokens']} tok in {row['ttft_s']}s = {row['prefill_tps']} t/s, "
                  f"{row['completion_tokens']} out at {row['decode_tps']} t/s  ({note})", flush=True)
        med = lambda k: (round(statistics.median([r[k] for r in rows if r.get(k) is not None]), 2)
                         if any(r.get(k) is not None for r in rows) else None)
        out["cells"].append({"cell": label, "requested_prompt_tokens": approx, "n": len(rows),
                             "prompt_tokens": med("prompt_tokens"), "ttft_s": med("ttft_s"),
                             "prefill_tps": med("prefill_tps"), "decode_tps": med("decode_tps"), "rows": rows})
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
