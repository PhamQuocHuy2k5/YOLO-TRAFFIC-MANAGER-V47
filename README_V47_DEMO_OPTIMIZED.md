# YOLO Traffic Manager V47 — DEMO OPTIMIZED (no training)

## Real improvements in this package
- Static photos with multiple vehicles: *after* full-frame and bounded tile detection, retry up to 5 cropped ROIs of vehicles whose plates were not yet uniquely matched. More candidate boxes do not imply plate recognition, and ambiguous matches remain unassigned.
- On high-accuracy still images, allow moderately blurred/small plate crops into the existing EasyOCR multi-variant pipeline instead of skipping all at the Laplacian threshold. Totally blank/too-small crops remain rejected.
- Includes a single installer that backs up the existing project and preserves `.venv`, `models`, config.ini and SQL data.
- Demo diagnostics are read-only: checks weights, CUDA, and config without pretending model accuracy has improved.

## IMPORTANT
No new model weights, datasets, or retraining are included. If `models/helmet.pt`, a license-plate detector, or `models/phone_use.pt` is missing, the corresponding AI feature cannot be guaranteed. Phone use stays disabled by default. The binary helmet model may mark "Nghi có mũ" but cannot distinguish a sunhat reliably. No actual accuracy improvement percentages are claimed.

## Quick start (new folder)
Open PowerShell in the directory containing `main.py`. Run:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\DEMO_READY_AND_RUN.ps1
```

Existing V47 folder: run `NANG_CAP_DEMO_OPT.ps1` in the new package and supply the existing project path. It updates only `app\anpr.py` (with backup); it does not change config, weights, SQL or Python packages.

For true evaluation: compare the same labeled images/video before and after, including exact-string plate OCR and false positives. Never infer a masked or totally unreadable plate.
