"""opinfo_diff.py BASE NEW: two result files of correctness-suite/pytorch/opinfo_compare_cpu.sh (results.txt for the
fp32 test_compare_cpu run, fp16.txt for --fp16), test by test.

Prints the status counts of both, then: tests that were ok in BASE and are not ok in NEW (regressions), tests that
were not ok in BASE and are ok in NEW, tests that changed between two non-ok states, and tests only in NEW that are
not ok (with the first 160 characters of their detail). Exit 1 if there is any regression.
"""
import collections
import sys


def load(path):
    d = {}
    for line in open(path):
        p = line.rstrip("\n").split(" ", 4)
        if len(p) >= 3 and p[0] == "RESULT":
            d[p[1]] = (p[2], p[4] if len(p) > 4 else "")
    return d


base, new = load(sys.argv[1]), load(sys.argv[2])
for name, d in (("base", base), ("new", new)):
    c = collections.Counter(s for s, _ in d.values())
    print(f"{name}: {len(d)} tests, " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
GOOD = {"ok", "skip", "xfail"}
reg = [(t, base[t][0], new[t]) for t in base if t in new and base[t][0] == "ok" and new[t][0] != "ok"]
fixed = [(t, base[t][0], new[t][0]) for t in base if t in new and base[t][0] != "ok" and new[t][0] == "ok"]
moved = [(t, base[t][0], new[t][0]) for t in base if t in new and base[t][0] not in GOOD and new[t][0] not in GOOD
         and base[t][0] != new[t][0]]
gone = [t for t in base if t not in new]
only_new_bad = [(t, new[t]) for t in new if t not in base and new[t][0] not in GOOD]
print(f"\nREGRESSIONS (ok in base, not ok now): {len(reg)}")
for t, b, (s, det) in reg:
    print(f"  {t}: {b} -> {s} {det[:160]}")
print(f"\nnot ok in base, ok now: {len(fixed)}")
for t, b, s in fixed:
    print(f"  {t}: {b} -> {s}")
print(f"\nchanged between non-ok states: {len(moved)}")
for t, b, s in moved:
    print(f"  {t}: {b} -> {s}")
print(f"\nin base only: {len(gone)} {gone[:20]}")
print(f"\nnew tests that are not ok: {len(only_new_bad)}")
for t, (s, det) in only_new_bad:
    print(f"  {t}: {s} {det[:160]}")
still = [t for t in base if t in new and base[t][0] not in GOOD and new[t][0] not in GOOD]
print(f"\nnot ok in both: {len(still)}")
print("  " + " ".join(still))
sys.exit(1 if reg else 0)
