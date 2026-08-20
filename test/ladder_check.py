"""Ladder quality gate for a lip library.

The library is indexed by (node, viseme, openness), but openness is just a RANK — what
the eye sees is the aperture behind it. A ladder can therefore have any number of rungs
and still show only a handful of distinct mouths; the pre-2026-08-16 businesswoman55
library had 77 rungs carrying ~9 distinct apertures (88-94% duplicates), which is what
made the mouth read as steppy.

This measures the three things that actually matter:

  distinct   how many rungs are genuinely different shapes
  max step   the largest aperture jump between adjacent rungs — the visible "pop"
             (the old node0/aa ladder jumped 2.0 -> 11.0 px between two rungs)
  peak       the widest aperture in the ladder. This must NOT rise against the
             reference: the scheduler's OPEN_SCALE/EMA tuning is frozen around the
             current range, so a higher peak means "her mouth got bigger", not
             "smoother" — the exact regression a denser harvest could sneak in.

    python test/ladder_check.py <lips_dir> [--ref <lips_dir>] [--min-distinct N]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def ladders(lips_dir: Path) -> dict[tuple[int, str], list[float]]:
    """(node, viseme) -> apertures ordered by openness (i.e. ladder order)."""
    mf = lips_dir / "lips.json"
    idx = lips_dir / "lips.pack.idx.json"
    entries = json.loads((mf if mf.exists() else idx).read_text())
    entries = entries["frames"] if "frames" in entries else entries["entries"]
    out: dict[tuple[int, str], list] = collections.defaultdict(list)
    for e in entries:
        out[(int(e.get("node", 0)), e["viseme"])].append(
            (float(e["openness"]), float(e.get("aperture", 0.0))))
    return {k: [a for _o, a in sorted(v)] for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lips_dir")
    ap.add_argument("--ref", help="reference library to compare peaks against")
    ap.add_argument("--min-distinct", type=int, default=0,
                    help="fail if any non-sil ladder has fewer distinct apertures")
    ap.add_argument("--peak-tol", type=float, default=1.0,
                    help="px the peak aperture may exceed the reference by")
    a = ap.parse_args()

    L = ladders(Path(a.lips_dir))
    R = ladders(Path(a.ref)) if a.ref else {}

    rows, bad = [], 0
    per_vis: dict[str, list[int]] = collections.defaultdict(list)
    for (node, vis), aps in sorted(L.items()):
        if vis == "sil" or len(aps) < 2:
            continue
        distinct = len(set(round(x, 2) for x in aps))
        step = max(abs(aps[i] - aps[i - 1]) for i in range(1, len(aps)))
        peak = max(aps)
        per_vis[vis].append(distinct)
        note = ""
        if a.min_distinct and distinct < a.min_distinct:
            note += f" DISTINCT<{a.min_distinct}"
            bad += 1
        if R.get((node, vis)):
            rpeak = max(R[(node, vis)])
            if peak > rpeak + a.peak_tol:
                note += f" PEAK {peak:.1f} > ref {rpeak:.1f}"
                bad += 1
        rows.append((node, vis, len(aps), distinct, step, peak, note))

    print(f"{'node':>4} {'vis':<4} {'rungs':>6} {'distinct':>9} {'maxstep':>8} {'peak':>6}")
    for node, vis, n, d, s, p, note in rows:
        if note or node == 0:                       # node 0 in full, then only problems
            print(f"{node:>4} {vis:<4} {n:>6} {d:>9} {s:>8.2f} {p:>6.1f}{note}")

    print("\nper-viseme mean distinct (all nodes):")
    for vis in sorted(per_vis):
        v = per_vis[vis]
        print(f"  {vis:<4} {sum(v)/len(v):>6.1f}")
    tot = [d for _n, _v, _r, d, _s, _p, _x in rows]
    print(f"\nladders: {len(rows)}   mean distinct: {sum(tot)/max(len(tot),1):.1f}"
          f"   min: {min(tot) if tot else 0}")
    print(f"max adjacent step over all ladders: "
          f"{max((r[4] for r in rows), default=0):.2f} px")
    print("PASS" if not bad else f"FAIL ({bad} problem ladders)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
