"""Publish an avatar library to GCS: validate → pack → tracks → atlases → upload
versioned prefix → bump avatars/index.json.

    python -m generation.publish <avatar> <backing_dir> <lips_dir> <version> [--dry-run]

Refuses to publish when (node × viseme) coverage is missing for ANY node in the lip
manifest — node completeness is a pipeline invariant (per-frame pose visits, the v28
pale-lips bug class). Requires gcloud ADC or STORAGE_GCS_CREDENTIALS_JSON.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

DJEENI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DJEENI))


def validate(lips_dir: Path) -> dict:
    man = json.loads((lips_dir / "lips.json").read_text())
    nodes = {int(e.get("node", 0)) for e in man["frames"]}
    visemes = sorted({e["viseme"] for e in man["frames"]})
    missing = []
    for n in sorted(nodes):
        have = {e["viseme"] for e in man["frames"] if int(e.get("node", 0)) == n}
        for v in visemes:
            if v not in have:
                missing.append((n, v))
    if missing:
        raise SystemExit(f"REFUSED: library missing (node, viseme) coverage: {missing[:20]}"
                         f"{' …' if len(missing) > 20 else ''}")
    print(f"coverage OK: {len(nodes)} nodes × {len(visemes)} visemes")
    return man


def main() -> None:
    avatar, backing_dir, lips_dir, version = sys.argv[1:5]
    dry = "--dry-run" in sys.argv
    backing, lips = Path(backing_dir), Path(lips_dir)

    validate(lips)

    from render.pack_library import pack
    from render.make_atlases import make as make_atlases
    from render.make_tracks import make as make_tracks

    pack(str(lips))
    make_atlases(str(lips))
    make_tracks(str(backing), str(lips / "tracks.json"))

    # Stage the versioned tree (upload manifest lists sizes for the boot sync check).
    files: dict[str, int] = {}
    stage: list[tuple[Path, str]] = []
    for f in backing.glob("*"):
        if f.suffix in (".mp4", ".npy", ".json") and f.name != "tracks.json":
            stage.append((f, f"backing/{f.name}"))
    for rel in ("lips.pack", "lips.pack.idx.json", "lips.json", "tracks.json"):
        stage.append((lips / rel, f"lips/{rel}"))
    for f in (lips / "atlas").glob("*"):
        stage.append((f, f"lips/atlas/{f.name}"))
    ang = backing.parent / "angles.json"
    if ang.exists():
        stage.append((ang, "angles.json"))
    for src, rel in stage:
        files[rel] = src.stat().st_size

    manifest = {"avatar": avatar, "version": version, "files": files}
    prefix = f"avatars/{avatar}/{version}"
    print(f"{len(stage)} objects, {sum(files.values()) / 1e9:.2f} GB -> gs://…/{prefix}")
    if dry:
        return

    import os
    bucket = os.environ.get("STORAGE_GCS_BUCKET")
    if not bucket:
        raise SystemExit("STORAGE_GCS_BUCKET not set")
    from google.cloud import storage as gcs  # needs google-cloud-storage in this venv

    client = gcs.Client()
    b = client.bucket(bucket)
    for src, rel in stage:
        b.blob(f"{prefix}/{rel}").upload_from_filename(str(src))
    b.blob(f"{prefix}/manifest.json").upload_from_string(json.dumps(manifest))
    # Bump the index (read-modify-write; last writer wins — publishes are rare/manual).
    idx_blob = b.blob("avatars/index.json")
    try:
        idx = json.loads(idx_blob.download_as_bytes())
    except Exception:
        idx = {"avatars": []}
    idx["avatars"] = [a for a in idx.get("avatars", []) if a["name"] != avatar]
    idx["avatars"].append({"name": avatar, "currentVersion": version})
    idx_blob.upload_from_string(json.dumps(idx, indent=1))
    print(f"published {avatar} {version}")


if __name__ == "__main__":
    main()
