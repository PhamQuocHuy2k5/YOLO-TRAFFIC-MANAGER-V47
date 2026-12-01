"""Install optional, identified demo weights without training or overwriting existing weights.

No imported Torch or checkpoint deserialization is performed by this utility.
Only published sources and hashes are used. Human must accept the risk of
third-party PyTorch pickle checkpoints before running inference in the GUI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CATALOG = {
    "vehicle": {
        "repo": "Ultralytics/YOLO11", "filename": "yolo11s.pt",
        "target": "yolo11s.pt", "license": "AGPL-3.0",
        "sha256": None,
        "note": "Official COCO vehicle/person model; version may change in upstream main branch.",
    },
    "plate": {
        "repo": "neitpm/vn-plate-detection-benchmark",
        "filename": "weights/yolov8n_edge.pt",
        "target": "models/vn_license_plate.pt", "license": "MIT (publisher's model card)",
        "sha256": "873851543beeb9c6483c07e64b99400d1554a70244862b1cd70b62035b6431c2",
        "note": "Vietnamese plate BOX detector. Does not read characters; OCR is separate.",
    },
    "helmet": {
        "repo": "iam-tsr/yolov8n-helmet-detection",
        "filename": "best.pt",
        "target": "models/helmet.pt", "license": "MIT (publisher's model card)",
        "sha256": "c8eb324e365cf4faeab491d9cc301535ec745171b55e8b1acadea62be5101a9d",
        "note": "Only helmet/no_helmet labels; may confuse cloth hats and helmets.",
    },
    "phone": {
        "repo": "jashwanthpeddisetty0712/violation-detection-yolov8",
        "filename": "best.pt", "target": "models/phone_use.pt",
        "license": "NOT DECLARED by publisher. Personal academic evaluation only; review rights before redistribution.",
        "sha256": "04dd2796d8a507076fe1e208d996113ef37c08fc1586c40b509791523663aca8",
        "note": "EXPERIMENTAL motorcycle rider phone-use model, 5 classes incl. USING_MOBILE; unverified on Vietnam road images.",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_one(name: str, *, downloader=None) -> dict:
    spec = CATALOG[name]
    target = ROOT / spec["target"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return {"model": name, "status": "kept_existing", "path": str(target.relative_to(ROOT)),
                "sha256": sha256_file(target), "note": "Existing file never overwritten, not automatically trusted."}
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    # Hub provides cache + restart on partial network failure.
    cached = Path(downloader(repo_id=spec["repo"], filename=spec["filename"]))
    if not cached.is_file() or cached.stat().st_size < 100_000:
        raise ValueError(f"Downloaded model appears incomplete: {name}")
    actual = sha256_file(cached)
    expected = spec["sha256"]
    if expected and actual.lower() != expected:
        raise ValueError(f"SHA-256 MISMATCH for {name}! Expected {expected}, got {actual}. File not installed.")
    # Stage in target folder (same filesystem), then atomic promotion. Never clobber.
    staged = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{name}-", suffix=".download", dir=target.parent, delete=False) as temp:
            staged = Path(temp.name)
        shutil.copyfile(cached, staged)
        if sha256_file(staged) != actual:
            raise ValueError("Downloaded bytes changed while being staged")
        if target.exists():
            return {"model": name, "status": "kept_existing", "path": str(target.relative_to(ROOT))}
        # Exclusive create prevents loss of a file another installer just created.
        with target.open("xb") as out, staged.open("rb") as inp:
            shutil.copyfileobj(inp, out)
        return {"model": name, "status": "installed", "path": str(target.relative_to(ROOT)),
                "sha256": actual, "source": f"https://huggingface.co/{spec['repo']}",
                "license": spec["license"], "note": spec["note"]}
    except FileExistsError:
        return {"model": name, "status": "kept_existing", "path": str(target.relative_to(ROOT))}
    except Exception:
        # No partially written weights left, except if another task somehow created it.
        if target.exists() and target.stat().st_size < 100_000:
            target.unlink(missing_ok=True)
        raise
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Actually download weights; default only shows catalog")
    parser.add_argument("--accept-checkpoint-risk", action="store_true",
                        help="Acknowledge untrusted .pt files can run code when loaded by PyTorch")
    parser.add_argument("--models", nargs="+", choices=tuple(CATALOG), default=["vehicle", "plate", "helmet"])
    parser.add_argument("--accept-phone-unknown-license", action="store_true",
                        help="Explicitly permit downloading phone model without a declared redistribution license; for local academic evaluation only")
    args = parser.parse_args(argv)
    if not args.install:
        for name in args.models:
            spec = CATALOG[name]
            print(f"[{name}] {spec['repo']}/{spec['filename']} | {spec['license']} | {spec['target']}")
            print(f"       SHA256={spec['sha256'] or 'NOT PUBLISHED; provenance only'}")
        print("No download. To install: --install --accept-checkpoint-risk")
        return 0
    if not args.accept_checkpoint_risk:
        parser.error("Only install if you accept the risk of third-party PyTorch .pt files (add --accept-checkpoint-risk).")
    if "phone" in args.models and not args.accept_phone_unknown_license:
        parser.error("Phone model publisher did not state a redistribution license. For local academic evaluation only, add --accept-phone-unknown-license after reviewing MODEL_SOURCES.md")
    results = []
    for name in args.models:
        try:
            result = install_one(name)
            print(f"[{result['status'].upper()}] {name}: {result['path']}")
        except Exception as exc:
            result = {"model": name, "status": "failed", "error": str(exc)}
            print(f"[FAILED] {name}: {exc}", file=sys.stderr)
        results.append(result)
    output = ROOT / "outputs" / "MODEL_INSTALL_MANIFEST.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(), "models": results},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model installation receipt: {output}")
    return 1 if any(x['status'] == 'failed' for x in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
