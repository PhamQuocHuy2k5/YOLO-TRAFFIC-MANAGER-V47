# YOLO Traffic Manager V28.1 — Quality hardening

## Changes validated in code
- Lane detection: bound frame-to-frame persistence of missing left/right boundaries to 3 frames (configurable in constructor). Previously boundaries could persist indefinitely in a video when a line disappeared. `reset()` also resets age counters.
- Lane score: no longer adds a two-boundary bonus based on retained, non-current lane results.
- Zebra crossing: no longer invents a horizontal stop line when only a crosswalk is detected; they are distinct road markings. (If a real Hough horizontal segment exists it can still trigger stop-line candidate.)
- Traffic sign output: ignore non-finite scores/boxes or non-positive-area boxes and clip coordinates to actual frame dimensions.
- Traffic sign configuration: reject invalid confidence threshold and inference image size rather than silently accepting dangerous settings.
- New `test_v28_quality_hardening.py` verifies four cases without model weights.

## Actual tests executed
`python -m unittest discover -p 'test_*.py' -q` => Ran 47 tests; OK.
This does NOT validate ML detection quality, actual throughput, CUDA, GUI or SQL Server integrations.

## Missing integration dependencies in this container
customtkinter, ultralytics, easyocr, pyodbc, NVIDIA CUDA runtime, SQL Server, and sign model weights. These MUST be provisioned and tested on the user's Windows environment. `test_system.py` prints diagnostic FAIL statuses but is not a failing unittest assertion.

## Important limitations
- No measured improvement in mAP/Precision/Recall is claimed.
- Current lane model is classic Hough-based geometry and may fail for curves/occlusion and non-forward-looking camera angle.
- The feature for traffic signs remains opt-in and requires separately sourced, licensed model weights that support the intended classes (including Vietnam-specific signage where relevant).
- SQL data and existing structure were not edited.

## Next verification on Windows
1. Extract ZIP to fresh folder; run SETUP_WINDOWS.bat once; configure SQL Server with config.ini, and install proper licensed model weights.
2. Run test suite and RUN_APP.bat.
3. Compare baseline V28 vs V28.1 on SAME labeled video set, camera angle, device and thresholds.
4. Test lane disappearance (no stale persistent green lane), zebra-crossing-only scene (not mislabeled as stop line), invalid/partially-out-of-view signs, GUI wheel scroll, start/stop and outputs exports.
