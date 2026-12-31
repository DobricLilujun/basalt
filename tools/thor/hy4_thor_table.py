#!/usr/bin/env python3
"""tools/thor/hy4_thor_table.py - read the ~/bench run logs and print the rows for docs/thor-hy4-run.md.

Each run's log holds the prefill depths (`pp<N> <tokens> tokens, <t/s> t/s engine`) and the decode fixtures
(`<fixture> <t/s> t/s, accept <a>%`, from basalt-bench's table). This reads what is there and prints a markdown
row per run, so the document is written from the logs rather than from notes.
"""
import os
import re
import sys

BENCH = os.path.expanduser("~/bench")
ORDER = [
    ("A-ladder", "Hy4-flash NVFP4, `--kv fp8`, one slot: the context ladder"),
    ("A-decode", "Hy4-flash NVFP4, `--kv fp8`, the decode fixtures"),
    ("A-mmq", "the MMQ route (what sm_110 uses now), short ladder"),
    ("cmp", "the merged engine against the pre-merge engine"),
    ("S-kv-fp16", "`--kv fp16`"),
    ("S-exp-0", "`--expert-cache 0`"),
    ("S-exp-1200", "`--expert-cache 1200`"),
    ("S-nocublas", "`BASALT_THOR_NO_CUBLASLT_FP4=1`"),
    ("S-ple-ram", "`--ple-io ram`"),
    ("S-spec0", "`--spec 0` (no drafting)"),
    ("S-spec12", "`--spec 12`"),
    ("S-fp4-route", "`BASALT_THOR_MOE_MODE=fp4` (the substituted block-scaled MMA)"),
    ("B-ladder", "Hy4-flash Q4_K/Q3_K hybrid, `--kv fp8`: the context ladder"),
    ("B-decode", "Hy4-flash Q4_K/Q3_K hybrid, `--kv fp8`: the decode fixtures"),
]

PP = re.compile(r"pp(\d+)\s+(\d+) tokens, ([\d.]+) t/s engine, ([\d.]+) t/s wall")
DEC = re.compile(r"^\|\s*(conv|struct|prose)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+|-)")
ERR = re.compile(r"(error|refused|not supported|refuses)", re.I)


def rows(name):
    p = os.path.join(BENCH, name + ".log")
    if not os.path.exists(p):
        return None
    txt = open(p, errors="replace").read()
    pp = [(int(a), int(b), float(c)) for a, b, c, _ in PP.findall(txt)]
    dec = [(m[0], float(m[1]), m[2]) for m in DEC.findall(txt)]
    err = [l.strip() for l in txt.splitlines() if ERR.search(l) and "warning: " not in l][:1]
    return pp, dec, err


def main():
    for name, what in ORDER:
        r = rows(name)
        if r is None:
            print(f"| {what} | (not run) |")
            continue
        pp, dec, err = r
        cells = [f"{d//1024}K: **{int(round(t))}**" if False else f"{d//1024}K {round(t)}" for d, n, t in pp]
        decs = ", ".join(f"{k} {v}" for k, v, a in dec)
        tail = f" — {err[0][:90]}" if err and not pp and not dec else ""
        print(f"| {what} | {' · '.join(cells) if cells else '-'} | {decs or '-'}{tail} |")


if __name__ == "__main__":
    sys.exit(main())
