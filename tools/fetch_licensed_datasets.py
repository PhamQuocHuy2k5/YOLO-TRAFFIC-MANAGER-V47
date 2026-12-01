"""License-aware dataset acquisition; never scrape arbitrary websites.

Usage:
    python -m tools.fetch_licensed_datasets --catalog
    $env:ROBOFLOW_API_KEY="YOUR_KEY"  # Windows PowerShell; never commit it
    python -m tools.fetch_licensed_datasets --source headwear --accept-license
    python -m tools.fetch_licensed_datasets --source all --accept-license

Requires: pip install roboflow. Roboflow Universe downloads may require login,
API key, account terms, and attribution. No credentials are saved to disk.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone

SOURCES = {
    "plates_vn": dict(workspace="minhtam", project="vietnam-license-plate-hjswj-1rqzw",
                      version=6, license="CC BY 4.0", task="plate", approx_images=4534,
                      url="https://universe.roboflow.com/minhtam/vietnam-license-plate-hjswj-1rqzw/dataset/6",
                      note="Plate detection boxes; OCR text labels may NOT be included."),
    "headwear": dict(workspace="loz-me-dat", project="helmet-detection-traffic",
                     version=1, license="CC BY 4.0", task="headwear", approx_images=827,
                     url="https://universe.roboflow.com/loz-me-dat/helmet-detection-traffic/dataset/1",
                     note="Contains helmet, cap, no_helmet and irrelevant rider/motorbike classes; must remap."),
    "phone_rider": dict(workspace="vishnu-7vhoj", project="mobile-use-utkyr",
                        version=2, license="CC BY 4.0", task="phone", approx_images=1296,
                        url="https://universe.roboflow.com/vishnu-7vhoj/mobile-use-utkyr/dataset/2",
                        note="Contains rider using phone and mobile objects; mobile alone is NOT evidence of use."),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", action="store_true")
    ap.add_argument("--source", choices=[*SOURCES, "all"])
    ap.add_argument("--accept-license", action="store_true", help="Confirm source/license review; required to download")
    ap.add_argument("--out", default="datasets/source_downloads")
    ns = ap.parse_args(argv)
    if ns.catalog or ns.source is None:
        print(json.dumps(SOURCES, ensure_ascii=False, indent=2))
        return 0
    if not ns.accept_license:
        ap.error("Review the dataset page and CC BY conditions, then pass --accept-license")
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        ap.error("ROBOFLOW_API_KEY is missing. Obtain a key via your Roboflow account; do not paste it in chat.")
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        ap.error("Missing optional SDK. Run: python -m pip install roboflow")
    rf = Roboflow(api_key=key)
    target = Path(ns.out).resolve()
    target.mkdir(parents=True, exist_ok=True)
    selected = list(SOURCES) if ns.source == "all" else [ns.source]
    failures = 0
    for name in selected:
        cfg = SOURCES[name]
        dest = target / name
        dest.mkdir(parents=True, exist_ok=True)
        try:
            project = rf.workspace(cfg["workspace"]).project(cfg["project"])
            dataset = project.version(cfg["version"]).download("yolov8", location=str(dest))
            manifest = {**cfg, "dataset_name": name, "downloaded_at": datetime.now(timezone.utc).isoformat(),
                        "local_path": str(Path(dataset.location).resolve()),
                        "license_accepted_by_user": True,
                        "warning": "Manually inspect labels, duplicates, provenance, and domain match before training."}
            (dest / "PROVENANCE.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[DOWNLOADED] {name}: {dataset.location}")
        except Exception as exc:
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}")
            failures += 1
    return 1 if failures else 0

if __name__ == '__main__':
    raise SystemExit(main())
