# YOLO Traffic Manager V46 — AI accuracy training & Vietnamese traffic signs

## Exactly what this package includes

- Full V46 source with the existing helmet UI fix.
- Headwear display: **Có mũ (bảo hiểm)**, **Có mũ (nón che nắng)**, or **Nghi có mũ** for uncertain binary-model results.
- Dedicated three-class YOLO training tool: `helmet`, `sun_hat`, `no_helmet`.
- Installer for an existing third-party Vietnamese sign model supporting **56**, not all, Vietnamese sign classes.
- Dataset validation, independent held-out test metrics and automatic backup/installation only if quality gates pass.

**Model weights for a trained three-class helmet detector are NOT included.** A checkpoint cannot be legitimately trained without a sufficiently large, correctly labeled dataset. The sign weights download on your own PC when you run setup with Internet.

## Windows instructions

1. Extract ZIP to a separate directory. Do not overwrite the working V46 copy or SQL data.
2. Open PowerShell in the folder containing `main.py`.
3. Run `pwsh -NoProfile -ExecutionPolicy Bypass -File .\CAI_BIEN_BAO_VA_CHUAN_BI_TRAIN.ps1`.
4. The sign model download is attempted, validated with an ONNX smoke test, then enabled in `config.ini` only if valid. It recognizes 56 classes, not all Vietnamese traffic signs.
5. Create your labeled dataset in `dataset/headwear` using the exact structure below. **Only afterward** run `pwsh -NoProfile -ExecutionPolicy Bypass -File .\TRAIN_HELMET_3_CLASS.ps1`.
6. When the trained detector passes test gates, `models/helmet.pt` is automatically backed up and replaced. Open `RUN_APP.bat` and enable the helmet switch.

## Dataset structure: YOLO detection format

```
dataset/headwear/
  images/train/*.jpg       labels/train/*.txt
  images/val/*.jpg         labels/val/*.txt
  images/test/*.jpg        labels/test/*.txt
```

One `.txt` per image (empty if no relevant object). Each nonempty line: `class_id x_center y_center width height` all coordinates normalized to [0,1]. The **head/headwear** bounding box must be labeled, not the whole motorcycle/person. Classes, exact order:

- `0 helmet`: genuine protective motorcycle helmet.
- `1 sun_hat`: non-protective fabric hat, baseball cap, sun hat, bucket hat, straw hat.
- `2 no_helmet`: visible bare head, no headwear.

Use real Vietnamese traffic images with both daylight and night, occlusions, rain, multiple riders. Do not label indistinguishable/occluded heads as `no_helmet`; omit or mark uncertain images for review. Avoid train/test leakage: adjacent video frames from the same clip belong to the SAME split. Get image usage and annotation rights.

Suggested initial collection goal: 500–1000+ annotated head regions per class, with substantial held-out test coverage. More diverse, correctly annotated samples matter more than nominal counts. Small data may train a pilot but is not sufficient for a defensible accuracy claim.

### Metrics and acceptance

Training uses pretrained Ultralytics YOLO (`yolo11n.pt` by default), produces evaluation on **test** and saves results under `runs_headwear`. Default installation gates: total test mAP50 >= 0.70 AND every class test AP50 >= 0.55. **These are provisional gates, not a guarantee of safe real-world performance.** Review confusion matrix and test failure examples; no deployment just because gate passes.

If you need preliminary experimentation, use: `python tools/train_headwear_v46.py --pilot` **without** `--install`. This is labeled experimental and cannot overwrite production model.

### Sign model

Repo: https://huggingface.co/liamxdev/vtsr — 56 VN sign classes, ONNX INT8, AGPL-3.0. `label-mapping.json` contains Vietnamese labels. Only label classes in the model can be detected. For all Vietnamese road signs, broader QCVN 41:2024/BGTVT class coverage and new labeled data are needed. The sign smoke test confirms file/runtime compatibility, not field accuracy.

### Important semantics

**`Có mũ` means some kind of headwear is present; it does not necessarily mean a protective road-safety helmet.** The UI subtype explicitly distinguishes protective vs sun hat, if a three-class validated checkpoint is available. A two-class model cannot reliably distinguish the two and still uses `Nghi có mũ`.

Never assert false traffic violations based on this model. Retain SQL backups and previous working V46 version. All third-party checkpoints should come from trusted sources; PyTorch `.pt` can be unsafe when loaded from untrusted parties.
