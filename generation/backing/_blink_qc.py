"""Blink-QC workflow: audit a backing library's RECORDED blink schedules and clip-level
re-render anything that fails QC, until clean. Reliable because it reads the generator's
per-clip blink truth (clips.json), not pixels.

Pipeline (single GPU process; audit itself is just metadata math):
  1. calibrate  freeze per-feature robust stats + p70/p95 weirdness thresholds (once).
  2. audit      flag clips: multiblink (n_blinks != 1) and/or weird (>p70 loose / >p95 strict).
  3. re-render  (--apply) regenerate the flagged clips ONLY, forcing a clean single blink and
                rejecting weird schedules up front (cheap) so one render fixes each clip.
  4. re-audit   confirm; loop up to --max-pass.

Detectors map to the user's spec:
  multiblink — "more than one blink, period".
  weird30    — weird-blink LOOSE preset (~30% of existing blinks).
  weird5     — weird-blink STRICT preset (~5%).

Works for idle and talking (--library); talking is wired but only run when asked.

  python _blink_qc.py --library idle                       # dry-run audit report
  python _blink_qc.py --library idle --apply --modes multiblink,weird5
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/app")
import _blink_audit as audit  # noqa: E402

# library -> (clips dir, generator script, env for the generator).
LIBS = {
    "idle": {
        "dir": "/app/avatar_idle_angles/businesswoman55_drift/library",
        "gen": "/app/_gen_idle_drift.py",
        "env": {"AVATAR_ID": "dde25b87-07f8-408a-a9f6-94934815aa08", "AVATAR_NAME": "businesswoman55"},
        "sentinel": "_RERENDER_DONE",
        "n_levels": 6,    # the generator calls blink_schedule(nf, d, 6)
    },
    "talking": {
        "dir": "/app/avatar_idle_angles/businesswoman55/library",
        "gen": "/app/_gen_library_bw55.py",
        "env": {"AVATAR_ID": "dde25b87-07f8-408a-a9f6-94934815aa08", "AVATAR_NAME": "businesswoman55"},
        "sentinel": "_RERENDER_DONE",
        "n_levels": 12,   # the talking ladder length
    },
}


def rerender(lib, libdir, tags, calib_path, modes, calib):
    """Re-render the given clips (by filename) via the generator, forcing a clean single blink
    and (if a weird mode is active) rejecting schedules above that mode's threshold."""
    cfg = LIBS[lib]
    sentinel = Path(libdir) / cfg["sentinel"]
    sentinel.unlink(missing_ok=True)
    env = {**os.environ, **cfg["env"],
           "RERENDER_TAGS": ",".join(tags),
           "BLINK_FORCE_SINGLE": "1", "BLINK_CALIB": calib_path}
    if lib == "talking":
        env["TALK_OUT"] = libdir   # write back into whichever (staging/live) dir we're QC-ing
    if "weird5" in modes:
        env["BLINK_MAX_WEIRD"] = str(calib["thr_strict"])
    elif "weird30" in modes:
        env["BLINK_MAX_WEIRD"] = str(calib["thr_loose"])
    print(f"  re-rendering {len(tags)} clip(s)", flush=True)
    # New session so the generator's killpg teardown (CUDA-hang fix) doesn't kill US.
    p = subprocess.Popen([sys.executable, cfg["gen"]], env=env, start_new_session=True)
    p.wait()
    if not sentinel.exists():
        raise SystemExit("re-render did not complete (sentinel missing) — check generator output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True, choices=list(LIBS))
    ap.add_argument("--modes", default="multiblink,weird5",
                    help="comma list of multiblink,weird30,weird5")
    ap.add_argument("--apply", action="store_true", help="actually re-render flagged clips")
    ap.add_argument("--recalibrate", action="store_true", help="refreeze the weirdness thresholds")
    ap.add_argument("--dir", default=None, help="override the library dir (e.g. a staging dir before swap)")
    ap.add_argument("--max-pass", type=int, default=3)
    args = ap.parse_args()
    cfg = LIBS[args.library]
    libdir = args.dir or cfg["dir"]
    modes = set(args.modes.split(","))
    bad = modes - {"multiblink", "weird30", "weird5"}
    if bad:
        raise SystemExit(f"unknown modes: {bad}")

    clips, nframes = audit.load_library(libdir)
    calib_path = str(Path(libdir) / "_blink_calib.json")
    # Weirdness thresholds are FROZEN once (on the natural generative distribution) and reused,
    # so 'clean' is a fixed bar the loop converges to — re-calibrating every run would always
    # re-flag the new relative-worst and never terminate. --recalibrate refreezes (after a regen).
    if args.recalibrate or not Path(calib_path).exists():
        levels = sorted({c["d"] for c in clips})
        calib = audit.calibrate_population(nframes, levels, cfg["n_levels"])
        json.dump(calib, open(calib_path, "w"), indent=1)
        print(f"froze calibration on the natural {args.library} distribution "
              f"(levels {levels}, {calib['n_blinks']} samples)")
    else:
        calib = json.load(open(calib_path))
        print(f"using frozen calibration ({calib.get('source','?')}, n={calib.get('n_blinks','?')})")
    counts = [c.get("n_blinks", len(c.get("blinks", []))) for c in clips]
    print(f"=== blink-QC [{args.library}] {len(clips)} clips, nframes={nframes} ===")
    print(f"blink-count dist: { {c: counts.count(c) for c in sorted(set(counts))} }")
    print(f"weirdness pcts: { {k: round(v,2) for k,v in calib['pcts'].items()} }")
    print(f"thr_loose(p{calib['p_loose']})={calib['thr_loose']:.2f}  "
          f"thr_strict(p{calib['p_strict']})={calib['thr_strict']:.2f}")
    for m in ("multiblink", "weird30", "weird5"):
        n = len(audit.flag(clips, nframes, calib, {m}))
        print(f"  [{m}] flags {n}/{len(clips)}")

    flagged = audit.flag(clips, nframes, calib, modes)
    print(f"\nmodes {sorted(modes)} -> {len(flagged)} clips flagged:")
    for fn, info in sorted(flagged.items()):
        print(f"    {fn}: {info['reason']}")

    if not args.apply:
        print("\n(dry run — pass --apply to re-render the flagged clips)")
        return
    if not flagged:
        print("\nnothing to re-render; library is clean.")
        return

    for p in range(1, args.max_pass + 1):
        tags = sorted(flagged.keys())
        print(f"\n--- pass {p}: re-rendering {len(tags)} clip(s) ---", flush=True)
        t0 = time.time()
        rerender(args.library, libdir, tags, calib_path, modes, calib)
        clips, nframes = audit.load_library(libdir)        # reload refreshed metadata
        flagged = audit.flag(clips, nframes, calib, modes)  # re-audit vs FROZEN thresholds
        print(f"  pass {p} done in {time.time()-t0:.0f}s; {len(flagged)} still flagged", flush=True)
        if not flagged:
            print("\n✓ library is clean.")
            return
    print(f"\n⚠ {len(flagged)} clip(s) still flagged after {args.max_pass} passes:")
    for fn, info in sorted(flagged.items()):
        print(f"    {fn}: {info['reason']}")


if __name__ == "__main__":
    main()
