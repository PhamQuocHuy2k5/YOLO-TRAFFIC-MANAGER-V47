"""Download a third-party checkpoint ONLY when the user explicitly runs this script.

Weights are not part of the project. Model performance on Vietnamese traffic
is not independently validated. PyTorch checkpoints may contain pickled code;
only download from a source you trust.
"""
from pathlib import Path
import urllib.request
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "helmet.pt"
SOURCE = "https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/main/best.pt"

def main():
    if DEST.is_file() and DEST.stat().st_size > 100_000:
        print(f"Model already exists: {DEST}")
        return 0
    print("Source:", SOURCE)
    print("Model is community-provided, not validated on your demo data.")
    print("Only download pretrained weights from sources you trust.")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".partial")
    try:
        with urllib.request.urlopen(urllib.request.Request(SOURCE, headers={"User-Agent":"YOLO-HP/1.0"}), timeout=60) as response, tmp.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if tmp.stat().st_size < 100_000:
            raise RuntimeError("Downloaded file is too small to be model weights")
        # Model labels are checked by OptionalHelmetDetector on load.
        os.replace(tmp, DEST)
        print(f"Saved: {DEST} ({DEST.stat().st_size:,} bytes)")
        return 0
    except Exception as exc:
        print(f"Download failed: {exc}")
        return 1
    finally:
        tmp.unlink(missing_ok=True)

if __name__ == "__main__":
    sys.exit(main())
