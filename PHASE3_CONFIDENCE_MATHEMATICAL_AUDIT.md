# SURE-UAV — Phase 3: Mathematical Audit of Perception Confidence and Uncertainty

## 1. Executive Summary
This audit evaluates the mathematical validity, normalization, calibration, and safety suitability of all confidence and uncertainty calculations in SURE-UAV (`Uncertainity/Coherence_map.py`, `perception/depth_estimator.py`, `perception/confidence_estimator.py`, `Victimdetection/detector.py`, and `fusion_1/ups_vector.py`).

**Key finding:** None of the current perception confidence scores are calibrated probabilities. They are **heuristic reliability scores** (image-quality, gradient, or raw neural-network softmax/objectness scores) that are bounded in $[0, 1]$ but lack empirical calibration against ground-truth correctness. Furthermore, `ConfidenceEstimator` and `DepthEstimator` contain specific mathematical weaknesses (e.g., `local_var / (local_var.max() + 1e-8)` self-normalization makes a noisy flat depth map look identical to a sharp edge; `gray_image * 255` in `CoherenceMapComputer` assumes `[0, 1]` float input; `calculate_ttc` uses a dimensionless `area_ratio` proxy as physical distance).

| Component | Verdict |
| :--- | :--- |
| **Gabor / Coherence Map** (`Uncertainity/Coherence_map.py`) | **VALID HEURISTIC — NOT CALIBRATED** |
| **MiDaS Depth Estimator** (`perception/depth_estimator.py`) | **NEEDS VALIDATION** (outputs uncalibrated relative depth; no confidence) |
| **Confidence Estimator** (`perception/confidence_estimator.py`) | **MATHEMATICALLY INCORRECT** (self-normalizing `local_var / max` + uncalibrated heuristic) |
| **YOLO Dynamic Obstacle Detector** (`Victimdetection/detector.py`) | **NEEDS VALIDATION** (`conf` uncalibrated; `TTC` uses dimensionless proxy) |
| **Fusion / 14-D UPS** (`fusion_1/ups_vector.py`, `fusion_1/sensor_weights.py`) | **VALID HEURISTIC — NOT CALIBRATED** (preserves 14-D interface; combines heterogeneous heuristics) |

---

## 2. Existing Confidence Formulas

### A. Gabor / Coherence Map (`Uncertainity/Coherence_map.py:CoherenceMapComputer.compute`)
- **Global coherence**:
  $$C_{\text{raw}} = \sum_{s \in \{\text{small}, \text{normal}, \text{large}\}} w_s \cdot \text{phase\_consistency}_s, \quad C_{\text{global}} = \text{clip}(\text{mean}(C_{\text{raw}}), 0, 1)$$
- **Informativeness**:
  $$E_{\text{score}} = \text{clip}\left(\frac{\sum_s w_s e_s}{E_{\text{ref}}}, 0, 1\right), \quad \text{Edge}_{\text{score}} = \text{clip}\left(\frac{\text{count}(\text{Canny}) / N}{0.10}, 0, 1\right), \quad \text{Contrast}_{\text{score}} = \text{clip}\left(\frac{\sigma(\text{gray})}{0.20}, 0, 1\right)$$
  $$I = 0.5 \, E_{\text{score}} + 0.25 \, \text{Edge}_{\text{score}} + 0.25 \, \text{Contrast}_{\text{score}}$$
- **Global & Pixel Confidence**:
  $$\text{final\_conf} = \text{clip}\big(I \cdot (0.7 + 0.3 \, C_{\text{global}}), 0, 1\big), \quad \text{conf\_map} = \text{clip}\big(\text{GaussianBlur}(C_{\text{raw}}, 15\times 15) \cdot I, 0, 1\big)$$
- **Tier**: `SAFE` if $\text{final\_conf} \ge 0.45$ else `DANGER`.

### B. MiDaS Depth Estimator (`perception/depth_estimator.py:DepthEstimator.predict`)
- **Formula**: Raw MiDaS relative inverse-depth output resized via `cv2.resize(depth, (W, H))`.
- **Confidence**: None computed. No `NaN`/`Inf`/constant-map guards.

### C. Confidence Estimator (`perception/confidence_estimator.py:ConfidenceEstimator.estimate`)
- **Depth confidence map**:
  $$\text{local\_var} = G_{15\times 15}\big((D - G_{15\times 15}(D))^2\big), \quad D_{\text{conf}} = \text{clip}\left(1 - \frac{\text{local\_var}}{\max(\text{local\_var}) + 10^{-8}}, 0, 1\right)$$
- **Image quality**:
  $$S_{\text{sharp}} = \min\left(\frac{\text{Var}(\nabla^2 I)}{500}, 1.0\right), \quad S_{\text{bright}} \in \{1.0, 0.7, 0.3\}, \quad S_{\text{edge}} = \min\left(\frac{\text{count}(\text{Canny})}{N} \cdot 10, 1.0\right)$$
- **Mean & Map**:
  $$\bar{c} = \text{clip}(0.25 \, \bar{D}_{\text{conf}} + 0.35 \, S_{\text{sharp}} + 0.20 \, S_{\text{bright}} + 0.20 \, S_{\text{edge}}, 0, 1), \quad C_{\text{map}} = D_{\text{conf}} \cdot \bar{c}$$

### D. YOLO Dynamic Obstacle Detector (`Victimdetection/detector.py:DynamicObstacleDetector`)
- **Detection confidence**: Raw YOLOv8 `box.conf[0]` filtered by `detect_threshold = 0.20`.
- **Dynamic classification**: Farneback optical flow magnitude inside `[y1:y2, x1:x2]`; `is_moving = mean_flow > 0.8`.
- **TTC**:
  $$\text{area\_ratio} = \frac{\text{box\_area}}{H \cdot W}, \quad d_{\text{proxy}} = \frac{1}{\sqrt{\text{area\_ratio}} + 10^{-6}}, \quad \text{TTC} = \frac{d_{\text{proxy}}}{v_{\text{drone}} + 10^{-6}}$$
- **Victim separation**: `target_classes[0] = "person"` is explicitly commented as obstacle/rescuer tracking, not victim detection.

### E. Fusion / 14-D UPS (`fusion_1/ups_vector.py`, `fusion_1/sensor_weights.py`)
- Combines `GaborPipelineOutput` (`global_confidence`, `informativeness`) and `LidarPipelineOutput` (`p_surface`, `p_smoke`, `spatial_consistency`, `valid_echo_fraction`) into normalized weights $w_{\text{visual}}, w_{\text{lidar}}$ and derives `NavigationState` (`SAFE`, `CAUTION`, `DANGER`, `BLIND`).

---

## 3. File-by-File Mathematical Audit & Normalization Assessment

| File / Function | Inputs & Ranges | Output Range | Normalization Valid? | What It Actually Measures |
| :--- | :--- | :--- | :--- | :--- |
| `Coherence_map.py:compute` | `gray_image` assumed `[0, 1]` float | `[0, 1]` | **Valid** (clipped), but `gray_image * 255` breaks if input is `uint8` `[0, 255]`. | Heuristic texture/edge/contrast informativeness gated by multi-scale phase coherence. |
| `depth_estimator.py:predict` | `bgr_image` `uint8` `(H, W, 3)` | Unbounded `float32` | **No normalization** (relative inverse depth). | Relative depth ordering within a single frame; not comparable across frames. |
| `confidence_estimator.py:estimate` | `frame` `uint8`, `depth_map` `float` | `[0, 1]` | **Mathematically flawed**: `local_var / max(local_var)` normalizes by frame maximum, so a uniformly noisy map and a clean map with one sharp edge behave inconsistently. | Heuristic image quality (Laplacian variance, brightness, Canny) + relative depth smoothness. |
| `detector.py:detect` / `is_dynamic` / `calculate_ttc` | `frame` `uint8`, `box`, `drone_speed` | `conf` $\in [0.2, 1]$, `TTC` $\in (0, \infty)$ | `conf` is uncalibrated; `TTC` is **not in seconds** because $d_{\text{proxy}}$ is dimensionless. | Objectness/class score; pixel flow (includes ego-motion!); dimensionless area-ratio proxy. |

---

## 4. Aleatoric vs Epistemic Uncertainty Assessment
- **Aleatoric uncertainty** (sensor noise, smoke, blur): Partially captured by `CoherenceMapComputer` (`informativeness`, `edge_score`, `contrast_score`) and `ConfidenceEstimator` (`sharpness_score`, `brightness_score`).
- **Epistemic uncertainty** (out-of-distribution terrain, unfamiliar rubble, thermal-style frames): **Not measured anywhere.** Neither MiDaS nor YOLOv8 uses MC Dropout, Deep Ensembles, or OOD detection.
- **Heuristic reliability**: All current `[0, 1]` scores (`final_conf`, `mean_confidence`, `depth_conf_map`) are **heuristic reliability scores**, not calibrated probabilities.

---

## 5. Threshold Justification Assessment
- `SAFE_THRESHOLD = 0.45` (`Coherence_map.py`), `detect_threshold = 0.20` (`detector.py`), `mean_flow > 0.8` (`detector.py`), and `ConfidenceEstimator` thresholds (`0.75`, `0.45`, `lap_var / 500`) are **empirically unvalidated magic numbers** without Risk-Coverage or ROC/PR curve justification.

---

## 6. Advanced Uncertainty Methods Comparison

| Method | Suitability | Cost | Classification |
| :--- | :--- | :--- | :--- |
| **Image Quality Assessment (IQA)** (blur, noise, brightness, contrast) | Directly detects smoke, low light, motion blur | Very low (CPU) | **Recommended now** |
| **mAP & IoU-based threshold evaluation** | Evaluates YOLO `detect_threshold` on disaster data | Offline only | **Recommended now** |
| **Risk-Coverage curves & AURC** | Validates whether `final_conf` / `mean_confidence` actually reject errors | Offline only | **Recommended now** |
| **Temperature scaling** | Calibrates classification/detection confidence | Negligible | **Recommended later** |
| **Conformal Prediction** | Distribution-free coverage guarantees for acceptance/rejection | Low | **Recommended later** |
| **MC Dropout for object detection** | Epistemic uncertainty for YOLO; requires architectural changes | High ($N\times$ forward passes) | **Recommended later** |
| **Deep Ensembles for object detection** | Best epistemic uncertainty, but $M\times$ memory/compute | Very high | **Not necessary for our current architecture** |
| **Predictive entropy & mutual information (BALD)** | Requires stochastic/ensemble posteriors | High | **Recommended later** |
| **Bounding-box localization uncertainty** | Requires Gaussian/probabilistic box head | Medium | **Recommended later** |
| **Pixel-wise entropy for segmentation** | Useful only once semantic segmentation is added | Medium | **Not necessary for our current architecture** |

---

## 7. UAV-Specific Failure Analysis

| Condition | Detected By Current System? | Gap / Failure Mode |
| :--- | :--- | :--- |
| **Smoke and dust** | Partially (`Coherence_map` contrast/edge drop) | `ConfidenceEstimator` `local_var / max` can still report high `depth_score`. |
| **Motion blur** | Partially (`sharpness_score` Laplacian variance) | Farneback optical flow in `is_dynamic` mistakes ego-motion blur for object motion. |
| **Low light** | Partially (`brightness_score` drops to `0.3`) | `Coherence_map` `contrast_score` may still be high if artificial noise/gain is present. |
| **Occlusion / Rubble / Unfamiliar terrain** | **Undetected** | No epistemic uncertainty; YOLO/MiDaS can be overconfident on OOD rubble. |
| **Partial LiDAR degradation** | Detected in `fusion_1` (`valid_echo_fraction`) | Not fed back into visual perception. |
| **Camera frame drops / Misaligned timestamps** | **Undetected** in perception | Handled by Phase 2 `SensorSynchronizer` & `SensorHealthMonitor` once integrated. |

---

## 8. Identified Mathematical Errors & Design Weaknesses
1. **`ConfidenceEstimator` self-normalization**: `local_var / (local_var.max() + 1e-8)` makes depth confidence depend on the single noisiest pixel in the frame.
2. **`CoherenceMapComputer` input scale assumption**: `gray_image * 255` assumes `[0, 1]` float; `uint8` `[0, 255]` overflows.
3. **`calculate_ttc` units**: Uses dimensionless `1 / sqrt(area_ratio)` as distance, so `TTC` is not in seconds.
4. **Ego-motion in `is_dynamic`**: Optical flow inside the bounding box is not compensated for UAV camera motion.
5. **No `NaN`/`Inf` guards** in `DepthEstimator.predict()`.

---

## 9. Recommended Corrections (Prioritized)
1. **High**: Fix `ConfidenceEstimator` depth variance normalization (use a fixed/calibrated scale instead of `local_var.max()`).
2. **High**: Add `NaN`/`Inf`/constant-map guards to `DepthEstimator.predict()`.
3. **Medium**: Validate `CoherenceMapComputer` input dtype/range (`[0, 1]` vs `[0, 255]`).
4. **Medium**: Document `calculate_ttc` as a relative TTC proxy (or gate it on metric depth/LiDAR when available).
5. **Low (Offline)**: Run Risk-Coverage / AURC and mAP/IoU calibration on disaster datasets.

---

## 10. Proposed Confidence Architecture for Phase 3 & Required Validation
- **Phase 3 Consolidation**: Wrap existing outputs in typed dataclasses (`DepthOutput` with `is_metric=False`, `GaborPerceptionOutput`, `ObstacleDetectionOutput` with `victim_probability=None`) without altering the 14-D UPS.
- **Required Unit Tests & Validation**:
  - Test `NaN`/`Inf`/constant-image handling in `DepthEstimator` and `ConfidenceEstimator`.
  - Test `uint8` vs `float32` input handling in `CoherenceMapComputer`.
  - Offline Risk-Coverage (AURC) evaluation on recorded Gazebo/disaster frames before trusting thresholds for autonomous flight.
