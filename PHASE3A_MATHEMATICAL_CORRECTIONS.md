# SURE-UAV — Phase 3A: Mathematical Corrections & Regression Testing

## 1. ConfidenceEstimator (`perception/confidence_estimator.py`)
- **Original problem**: `depth_conf_map = 1.0 - local_var / (local_var.max() + 1e-8)` normalized by each frame's maximum local variance, making depth confidence depend on unrelated pixels and allowing uniformly noisy maps to appear confident.
- **Original vs corrected formula**:
  - Original: $C_{\text{depth}} = \text{clip}(1 - V_{\text{local}} / (\max(V_{\text{local}}) + \epsilon), 0, 1)$
  - Corrected: $C_{\text{depth}} = \text{clip}(1 - V_{\text{local}} / \text{depth\_var\_scale}, 0, 1)$ with configurable `depth_var_scale = 0.05`.
- **Validation added**: Rejects empty, non-2D/non-3-channel, or `NaN`/`Inf` inputs.
- **Calibration status**: `depth_var_scale` is an uncalibrated heuristic parameter; bounding in $[0, 1]$ does **not** make the score a calibrated probability. Empirical calibration against ground-truth depth error remains required.

## 2. DepthEstimator (`perception/depth_estimator.py`)
- **Correction**: Added input validation (`(H, W, 3)` finite `bgr_image`) and post-inference output validation (2D, non-empty, finite — raises `ValueError` on `NaN`/`Inf`). Sets `self.last_is_degenerate = True` when the output is constant (`ptp < 1e-8`).
- **Semantics**: Preserves uncalibrated relative depth; never claims metric depth.

## 3. CoherenceMapComputer (`Uncertainity/Coherence_map.py`)
- **Original problem**: `gray_image * 255` overflowed on `uint8` `[0, 255]` inputs and mis-scaled `float` `[0, 255]` inputs.
- **Correction**: Normalizes `uint8 [0, 255]`, `float [0, 1]`, and `float [0, 255]` into consistent internal `float32 [0, 1]` and `uint8 [0, 255]` representations; rejects empty, non-2D, or `NaN`/`Inf` inputs.

## 4. DynamicObstacleDetector (`Victimdetection/detector.py`)
- **Correction**: Documented `calculate_ttc()` as a **dimensionless relative proxy** (not physical seconds) and `is_dynamic()` as uncompensated for UAV ego-motion. Added safe guards for non-positive/non-finite `area` and `drone_speed` (returning `inf`).

## 5. Compatibility & Remaining Requirements
- Preserved all existing function signatures, return types, and the 14-D UPS (`fusion_1/ups_vector.py`).
- Empirical calibration (Risk-Coverage / AURC, mAP/IoU) and Phase 3B consolidation remain deferred until approval.
