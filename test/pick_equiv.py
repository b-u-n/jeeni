"""Proves the (node, viseme) index in lip_pack is a pure speedup: the indexed _cands
returns candidate lists IDENTICAL to the linear scan it replaced — same members, same
ORDER (pick() breaks openness ties with min(), which keeps the first-seen key), and the
same FALLBACKS accounting.

Covers the real library plus synthetic misses that exercise the whole fallback chain
(missing node, missing viseme, missing both), which a fixture render never reaches.

    python test/pick_equiv.py [lips_dir]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from render import lip_pack  # noqa: E402
from render.lip_pack import Key, LipFrame  # noqa: E402


def linear_cands(frames: dict[Key, LipFrame], node: int, viseme: str) -> tuple[list[Key], int]:
    """The pre-index implementation, verbatim, with its FALLBACKS side effect counted."""
    fb = 0
    cands = [k for k in frames if k[0] == node and k[1] == viseme]
    if not cands:
        fb += 1
        cands = [k for k in frames if k[1] == viseme]
    if not cands:
        cands = [k for k in frames if k[0] == node and k[1] == "sil"] or list(frames)
    return cands, fb


def indexed_cands(frames, node: int, viseme: str) -> tuple[list[Key], int]:
    before = lip_pack.FALLBACKS
    cands = lip_pack._cands(frames, node, viseme)
    return list(cands), lip_pack.FALLBACKS - before


def main() -> None:
    lips = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DJEENI_LIPS_DIR")
    if not lips:
        sys.exit("need a lips dir (argv[1] or DJEENI_LIPS_DIR)")

    _manifest, frames = lip_pack.load_library(lips)
    assert hasattr(frames, "_by_nv"), "load_library did not return an indexed LipLibrary"
    print(f"library: {len(frames)} entries from {lips}")

    nodes = sorted({k[0] for k in frames})
    visemes = sorted({k[1] for k in frames})
    # Real combinations + synthetic misses covering every branch of the fallback chain.
    cases = [(n, v) for n in nodes for v in visemes]
    cases += [(max(nodes) + 1, v) for v in visemes]          # missing node
    cases += [(n, "ZZZ") for n in nodes]                     # missing viseme
    cases += [(max(nodes) + 1, "ZZZ")]                       # missing both

    mismatches = 0
    for node, vis in cases:
        want, want_fb = linear_cands(frames, node, vis)
        got, got_fb = indexed_cands(frames, node, vis)
        if got != want:
            mismatches += 1
            if mismatches <= 5:
                print(f"  MISMATCH ({node}, {vis}): "
                      f"len {len(got)} vs {len(want)}; "
                      f"first differing at {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), 'n/a')}")
        if got_fb != want_fb:
            mismatches += 1
            print(f"  FALLBACK MISMATCH ({node}, {vis}): {got_fb} vs {want_fb}")

    # Timing on the real (node, viseme) pairs only — the path a render actually walks.
    real = [(n, v) for n in nodes for v in visemes]
    t0 = time.perf_counter()
    for node, vis in real:
        linear_cands(frames, node, vis)
    t_lin = time.perf_counter() - t0
    t0 = time.perf_counter()
    for node, vis in real:
        lip_pack._cands(frames, node, vis)
    t_idx = time.perf_counter() - t0

    print(f"cases: {len(cases)}  mismatches: {mismatches}")
    print(f"linear {t_lin * 1e3:.1f} ms  indexed {t_idx * 1e3:.1f} ms  "
          f"speedup {t_lin / max(t_idx, 1e-9):.0f}x  ({len(real)} lookups)")
    assert mismatches == 0, f"{mismatches} candidate-list divergences"
    print("PASS - indexed _cands is order-identical to the linear scan")


if __name__ == "__main__":
    main()
