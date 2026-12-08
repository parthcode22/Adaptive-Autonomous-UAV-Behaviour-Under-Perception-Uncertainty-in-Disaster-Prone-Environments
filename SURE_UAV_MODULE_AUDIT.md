# SURE-UAV: Complete Perception, Sensor Fusion, and Mapping Codebase Audit

**Audit Date:** 2026-12-07  
**Target Directories:** `fusion_1/`, `perception/`, `Uncertainity/`, `utils/`, `Victimdetection/`  
**Scope:** Inspection-only technical audit (no source files modified).

---

## 1. Executive Summary

The audited SURE-UAV codebase contains a **partially implemented, disconnected perception and fusion stack** built around a Gabor-filter visual coherence pipeline (`Uncertainity/`), a scalar weighted sensor-fusion layer (`fusion_1/`), standalone perception helpers (`perception/`), and a YOLOv8-based dynamic obstacle detector (`Victimdetection/`). The `utils/` directory is completely empty (`__init__.py` only).

### Key Findings
- **No 2D/3D spatial mapping exists.** None of the five directories produce occupancy grids, point clouds, 3D obstacle coordinates, or world-frame probability maps.
- **No victim detection exists in `Victimdetection/`.** `DynamicObstacleDetector` explicitly treats `person` (COCO class 0) as a static/moving obstacle/rescuer and defers victim detection to an unimplemented UWB `radar_flag` (`int`, 0 or 1).
- **Sensor fusion (`fusion_1/`) is a scalar state summarizer for PPO**, not spatial sensor fusion. It fuses 1D summary scalars (`global_confidence`, `p_surface`, `beta_estimate`) into a 14-dimensional `UnifiedPerceptualState` (UPS) vector.
- **Critical bugs exist** in `ups_vector.py` (mathematically unreachable `both_sensors_degraded` / `DominantSensor.NONE` condition), `detector.py` (hardcoded `yolov8s.pt` default when only `yolov8n.pt` is present, hardcoded `640x480` frame area, `prev_gray` overwritten per-detection in a loop), and `depth_estimator.py` (typo `"intel-isl/MiDas"` in `torch.hub.load` and unscaled relative depth).

---

## 2. Complete File Inventory

| Directory | File | Size | Status | Role |
| :--- | :--- | :--- | :--- | :--- |
| `fusion_1/` | `__init__.py` | 0 B | Empty | Package marker |
| `fusion_1/` | `ups_vector.py` | 19,292 B | Complete (with logic bug) | `UnifiedPerceptualState`, `NavigationState`, `DominantSensor`, `FusionThresholds` |
| `fusion_1/` | `sensor_weights.py` | 8,111 B | Complete | `SensorWeightComputer`, `VisualReliabilityInput`, `LidarReliabilityInput` |
| `fusion_1/` | `fusion_engine.py` | 13,973 B | Complete | `FusionEngine`, `GaborPipelineOutput`, `LidarPipelineOutput`, `OdometryInput` |
| `fusion_1/` | `fusion_pipeline.py` | 10,049 B | Complete | `FusionPipeline`, `FusionPipelineConfig`, rolling history & trend analysis |
| `perception/` | `__init__.py` | 0 B | Empty | Package marker |
| `perception/` | `sensor_manager.py` | 1,574 B | Complete (standalone) | `SensorManager` (mode selection, simulated IR/thermal) |
| `perception/` | `depth_estimator.py` | 752 B | Incomplete / Buggy | `DepthEstimator` (MiDaS_small wrapper) |
| `perception/` | `confidence_estimator.py` | 3,258 B | Complete (duplicate) | `ConfidenceEstimator` (depth + image quality confidence) |
| `Uncertainity/` | `__init__.py` | 0 B | Empty | Package marker |
| `Uncertainity/` | `Gabor_filter.py` | 4,856 B | Complete | `GaborFilterBank` (12-filter bank: 3 scales × 4 orientations) |
| `Uncertainity/` | `phase_extractor.py` | 10,057 B | Complete | `PhaseMapExtractor` (circular phase consistency & scale energy) |
| `Uncertainity/` | `Coherence_map.py` | 10,413 B | Complete | `CoherenceMapComputer` (confidence map, tier map, regional scores) |
| `Uncertainity/` | `segment_test.py` | 8,664 B | Test/Demo script | `CombinedImageSegmenter`, `DisasterImageTester` |
| `Uncertainity/` | `test_images/*` | ~3.3 MB | Test assets | 5 disaster JPGs + `combined.png` |
| `utils/` | `__init__.py` | 0 B | Empty | No utility modules implemented |
| `Victimdetection/` | `__init__.py` | 0 B | Empty | Package marker |
| `Victimdetection/` | `detector.py` | 6,762 B | Complete (misnamed) | `DynamicObstacleDetector` (YOLOv8 + Farneback optical flow) |
| `Victimdetection/` | `yolov8n.pt` | 6.55 MB | Binary weights | YOLOv8-nano PyTorch checkpoint |

---

## 3. File-by-File Inspection

### 3.1 `fusion_1/`
- **`ups_vector.py`**: Defines `DominantSensor` (`VISUAL`, `LIDAR`, `FUSED`, `NONE`), `NavigationState` (`SAFE`, `CAUTION`, `DANGER`, `BLIND`), `FusionThresholds`, and `UnifiedPerceptualState` (14-D PPO state vector). *Status:* Complete, but `both_sensors_degraded` / `both_low` is mathematically unreachable.
- **`sensor_weights.py`**: Defines `VisualReliabilityInput`, `LidarReliabilityInput`, `SensorWeightResult`, and `SensorWeightComputer`. Computes raw reliabilities, applies sigmoid sharpening (`k=8.0, m=0.5`), applies `WEIGHT_FLOOR=0.05`, and normalizes `w_visual + w_lidar = 1.0`. *Status:* Complete.
- **`fusion_engine.py`**: Defines `GaborPipelineOutput`, `LidarPipelineOutput`, `OdometryInput`, and `FusionEngine`. Fuses `scene_confidence`, `obstacle_confidence`, and `smoke_density`; tracks `_danger_timer` and `_last_signal_position` (Euclidean 3D distance to last `radar_flag=1`). *Status:* Complete.
- **`fusion_pipeline.py`**: Top-level orchestrator `FusionPipeline` with `FusionPipelineConfig`, `deque(maxlen=30)` history, `get_ppo_state()`, `get_display_metrics()`, trend slopes (`np.polyfit`), and `_fallback_gabor()` / `_fallback_lidar()`. *Status:* Complete.

### 3.2 `perception/`
- **`sensor_manager.py`**: `SensorManager` maps `mean_conf` to modes (`normal`, `reduce`, `cautious`, `hover`) and simulates IR (CLAHE) and thermal (`COLORMAP_INFERNO`) from RGB. *Status:* Standalone, not wired into `fusion_1/`.
- **`depth_estimator.py`**: `DepthEstimator` wraps `torch.hub.load("intel-isl/MiDaS", "MiDaS_small")`. *Status:* Buggy (`"intel-isl/MiDas"` typo on line 10) and returns uncalibrated relative depth.
- **`confidence_estimator.py`**: `ConfidenceEstimator` computes a depth-variance confidence map + Laplacian sharpness + brightness + Canny edge density. *Status:* Duplicate/parallel implementation to `Uncertainity/Coherence_map.py`, unused by `fusion_1/`.

### 3.3 `Uncertainity/`
- **`Gabor_filter.py`**: `GaborFilterBank` builds 12 quadrature Gabor filter pairs (`cos`/`sin`) across `scales=[2, 4, 8]` and `orientations=[0, 45, 90, 135]` (`ksize=31`, `gamma=0.5`, `lambd=2*sigma`).
- **`phase_extractor.py`**: `PhaseMapExtractor` computes per-scale `mean_magnitude`, `dominant_phase`, `phase_consistency` (circular mean `|mean(exp(1j * phases))|`), `scale_energy`, `fine_detail_score`, and `global_coherence`.
- **`Coherence_map.py`**: `CoherenceMapComputer` combines `phase_consistency` with `energy_score` (`ENERGY_REF=0.4`), `edge_score` (Canny / 0.10), and `contrast_score` (`std / 0.20`) into `informativeness`, `conf_map`, binary `tier_map` (`SAFE_THRESHOLD=0.45`), and 3-column regional scores (`left_conf`, `center_conf`, `right_conf`).
- **`segment_test.py`**: Offline test script that splits `combined.png` into 5 disaster images and runs `CoherenceMapComputer`.

### 3.4 `utils/`
- **`__init__.py`**: 0 bytes. No shared utilities, coordinate transforms, or config loaders exist.

### 3.5 `Victimdetection/`
- **`detector.py`**: `DynamicObstacleDetector` loads `ultralytics.YOLO(model_size)` (default `"yolov8s.pt"`, `conf=0.20`), filters 13 COCO classes (`0: "person"`, `56..75: "obstacle"`), estimates motion via `cv2.calcOpticalFlowFarneback` (`mean_flow > 0.8`), and computes a bounding-box-area proxy `calculate_ttc()`.
- **`yolov8n.pt`**: 6.55 MB YOLOv8-nano weights file.

---

## 4. Implemented Algorithms and Models

1. **Visual Uncertainty / Coherence (`Uncertainity/`)**: 12-filter Gabor bank → circular phase consistency → energy/edge/contrast informativeness gating → Gaussian-smoothed `conf_map` and 3-sector (`left`, `center`, `right`) scores.
2. **Depth Estimation (`perception/depth_estimator.py`)**: `MiDaS_small` monocular relative depth (uncalibrated).
3. **Dynamic Obstacle Detection (`Victimdetection/detector.py`)**: `YOLOv8` object detection + Farneback dense optical flow + area-ratio Time-To-Collision (TTC) proxy.
4. **Sensor Fusion (`fusion_1/`)**: Sigmoid-sharpened reliability weighting between `GaborPipelineOutput` and `LidarPipelineOutput` → scalar `UnifiedPerceptualState`.

---

## 5. Actual Architecture and Data Flow

```mermaid
flowchart LR
    CAM["Camera Frame (BGR)"] --> GABOR["Uncertainity/Coherence_map.py\n(Gabor + Edge + Contrast)"]
    CAM --> DET["Victimdetection/detector.py\n(YOLOv8 + Optical Flow)\n[DISCONNECTED]"]
    CAM --> DEPTH["perception/depth_estimator.py\n(MiDaS_small)\n[DISCONNECTED]"]
    CAM --> CONF2["perception/confidence_estimator.py\n(Laplacian + Canny + Depth Var)\n[DISCONNECTED]"]

    GABOR -->|"GaborPipelineOutput (scalars)"| FUSION["fusion_1/FusionPipeline\n(Weighted Scalar Fusion)"]
    LIDAR["LidarPipelineOutput\n(Fallback / Unimplemented)"] --> FUSION
    ODOM["OdometryInput\n(vx, vy, vz, yaw_rate, x, y, z)"] --> FUSION
    RADAR["UWB radar_flag (0/1)"] --> FUSION

    FUSION --> UPS["UnifiedPerceptualState\n(14-D PPO Vector)"]
```

**Key Observation:** `Victimdetection/`, `perception/`, and `utils/` are completely disconnected from `fusion_1/`. Even `Uncertainity/` is only conceptually aligned with `GaborPipelineOutput` (no adapter function exists in the audited directories).

---

## 6. Sensor-Fusion Assessment (`fusion_1/`)

- **Supported Inputs:** `GaborPipelineOutput`, `LidarPipelineOutput`, `OdometryInput`, `radar_flag`.
- **Camera / LiDAR / IMU / GPS:** Camera is represented only via Gabor scalars; LiDAR is represented by summary scalars (`p_surface`, `p_smoke`, `beta_estimate`, `obstacle_proximity`) with a hardcoded `_fallback_lidar()`; IMU is not directly handled (only `OdometryInput`); GPS is absent (GPS-denied design).
- **Synchronization & Timestamps:** No message synchronization or buffering. `FusionEngine.fuse()` uses `ts = timestamp or time.time()` and computes `dt = max(0.0, ts - self._last_timestamp)`.
- **Coordinate Frames:** `OdometryInput` mixes body-frame velocities (`vx, vy, vz`) with "absolute position" `(x, y, z)` without any frame IDs or rotation matrices.
- **Actual Fusion vs. Combination:** Performs weighted scalar averaging (`w_visual + w_lidar = 1.0`), not spatial or probabilistic grid/point-cloud fusion.

---

## 7. Uncertainty Estimation Assessment (`Uncertainity/` & `perception/`)

- **Methods:** `CoherenceMapComputer` uses Gabor phase consistency, Gabor energy (`ENERGY_REF=0.4`), Canny edge density (`/ 0.10`), and grayscale std-dev contrast (`/ 0.20`).
- **Spatial Granularity:** Produces per-pixel `conf_map` (`[H, W]`), per-pixel `tier_map`, and 3-column regional scalars (`left_conf`, `center_conf`, `right_conf`), plus `global_conf`.
- **Issues:**
  - **Duplicated logic:** `perception/confidence_estimator.py` implements an incompatible, separate confidence pipeline.
  - **Hardcoded thresholds:** `ENERGY_REF=0.4`, `SAFE_THRESHOLD=0.45`, Canny thresholds `(50, 150)` are hardcoded.
  - **Spatial mapping:** `conf_map` is in image-pixel coordinates `(H, W)`, not 2D/3D world coordinates.

---

## 8. Victim-Detection Assessment (`Victimdetection/`)

- **Architecture:** `ultralytics.YOLO` (`yolov8n.pt` present on disk, `yolov8s.pt` hardcoded as default in `__init__`).
- **Victim Classification:** **Does NOT detect victims.** Comments on lines 18–19 explicitly state: *"victim detection handled by UWB radar per locked arch"*. Visible, partially occluded, and buried victim categories are not implemented.
- **Outputs:** List of dicts `{"label", "conf", "box", "center", "area"}` in pixel coordinates. No timestamps, no 3D coordinates, no uncertainty.

---

## 9. Mapping Readiness Assessment

| Capability | Status | Notes |
| :--- | :--- | :--- |
| 2D/3D obstacle information | **Missing** | Only scalar `obstacle_confidence` and 2D pixel bounding boxes exist. |
| LiDAR point clouds / spatial features | **Missing** | Only `LidarPipelineOutput` summary scalars + `_fallback_lidar()`. |
| UAV pose and orientation | **Partially implemented** | `OdometryInput` has `(x, y, z, vx, vy, vz, yaw_rate)` but no roll/pitch/yaw quaternion or frame transforms. |
| Camera-derived victim detections | **Missing** | `DynamicObstacleDetector` only detects generic obstacles/persons; victim detection is deferred to `radar_flag`. |
| Depth information | **Available but requires correction** | `DepthEstimator` has a `torch.hub.load` typo (`"intel-isl/MiDas"`) and outputs uncalibrated relative depth. |
| Spatial coordinates of detections | **Missing** | Only 2D pixel `(x1, y1, x2, y2)` boxes exist; no camera intrinsics or depth-to-3D projection. |
| Victim probability | **Missing** | Only binary `radar_flag` (`0` or `1`) exists. |
| Danger probability | **Partially implemented** | `CoherenceMapComputer` outputs pixel-space `danger_ratio` and `tier_map`, not world-frame danger probability. |
| Perception uncertainty | **Available but requires correction** | `CoherenceMapComputer` produces `conf_map` (`1 - conf_map` = uncertainty) in image space, not world space. |
| Timestamped observations | **Partially implemented** | `UnifiedPerceptualState.timestamp` exists; `detector.py` and `Coherence_map.py` do not attach timestamps. |

---

## 10. Global-Planner Compatibility Assessment (`planner/global_planner/`)

The global planner (`GlobalPlanner`) expects:
- `occupancy_grid`: 2D `np.ndarray` `(H, W)` in world coordinates with `resolution` (m/cell) and `origin` `(x, y)`.
- `start_world`: `(x, y)` in meters.
- `candidate_regions`: `Sequence[CandidateRegion]` with world `(x, y)` and probabilities.
- `victim_map`, `danger_map`, `uncertainty_map`, `coverage_map`: 2D `np.ndarray` `(H, W)` aligned to `occupancy_grid`.

**Gaps & Required Conversions:**
1. **No 2D Grid Projection:** All perception outputs are either 1D scalars (`UnifiedPerceptualState`) or 2D camera-frame pixel arrays (`conf_map`, `depth`). A **Mapper** module is required to project depth/LiDAR + pose into a 2D world-frame `occupancy_grid` and probability maps.
2. **Coordinate Frame & Resolution:** `OdometryInput` provides `(x, y, z)` without yaw/attitude, which is insufficient to project camera-frame detections into world `(x, y)`.
3. **Victim Probability Map:** `radar_flag` is a single binary scalar; it must be accumulated spatially (e.g., Gaussian splat at UAV/sensor footprint) to populate `victim_map`.

---

## 11. Critical and High-Priority Bugs

1. **[CRITICAL] `fusion_1/ups_vector.py` (`derive_navigation_state`, `derive_dominant_sensor`)**:
   - **Problem:** `both_sensors_degraded` / `both_low` checks `w_visual < 0.10 and w_lidar < 0.10`. Because `SensorWeightResult.__post_init__` normalizes `w_visual + w_lidar = 1.0`, this condition is **mathematically impossible**.
   - **Impact:** `DominantSensor.NONE` is never returned, and `NavigationState.BLIND` can never trigger via sensor degradation (only via `danger_timer >= 5.0`).
   - **Fix:** Check raw reliabilities (`r_visual`, `r_lidar`) before normalization, or check `scene_conf < thresh.SCENE_BLIND_MAX` directly.

2. **[CRITICAL] `perception/depth_estimator.py` (`DepthEstimator.__init__`, line 10)**:
   - **Problem:** `torch.hub.load("intel-isl/MiDas", "transforms")` has a capitalization typo (`MiDas` instead of `MiDaS`).
   - **Impact:** Fails on case-sensitive systems/hub lookups.
   - **Fix:** Change `"intel-isl/MiDas"` to `"intel-isl/MiDaS"`.

3. **[HIGH] `Victimdetection/detector.py` (`DynamicObstacleDetector.__init__`, line 6)**:
   - **Problem:** Default `model_size="yolov8s.pt"`, while only `yolov8n.pt` exists in `Victimdetection/`.
   - **Impact:** Instantiating `DynamicObstacleDetector()` without arguments attempts a network download or fails offline.
   - **Fix:** Default to `"Victimdetection/yolov8n.pt"` (or resolve relative to `__file__`).

4. **[HIGH] `Victimdetection/detector.py` (`DynamicObstacleDetector.is_dynamic`, line 123)**:
   - **Problem:** `self.prev_gray = gray` is updated *inside* `is_dynamic()`, which is called in a loop over each detection in the same frame. After the first detection, `prev_gray == gray`, so all subsequent detections in the same frame report `mean_flow = 0.0` (`is_moving = False`).
   - **Impact:** Only the first detected object per frame can ever be classified as moving.
   - **Fix:** Update `self.prev_gray = gray` once per frame *after* all detections are processed.

---

## 12. Medium- and Low-Priority Issues

- **[MEDIUM] `Victimdetection/detector.py` (`calculate_ttc`, line 133):** Hardcodes `frame_area = 640 * 480` instead of using `frame.shape[0] * frame.shape[1]`.
- **[MEDIUM] `perception/confidence_estimator.py`:** Duplicates uncertainty/confidence estimation separately from `Uncertainity/Coherence_map.py` with different thresholds and formulas.
- **[MEDIUM] `Uncertainity/phase_extractor.py` (line 152):** Contains debug `print("Fine detail received:", ...)` in `extract()`.
- **[LOW] Naming & Structure:** `Uncertainity/` is misspelled (missing `i` → `Uncertainty/`), and `utils/` is empty.

---

## 13. Recommended Corrections

1. Fix `both_sensors_degraded` in `fusion_1/ups_vector.py` using pre-normalization `r_visual` / `r_lidar`.
2. Fix `"intel-isl/MiDaS"` typo in `perception/depth_estimator.py`.
3. Fix `prev_gray` per-frame update and `yolov8n.pt` default path in `Victimdetection/detector.py`.
4. Consolidate `perception/confidence_estimator.py` and `Uncertainity/Coherence_map.py` into a single uncertainty interface.

---

## 14. Proposed Future Project Structure

```text
sure_uav/
├── interfaces/          # Shared dataclasses (Odometry, Detection2D/3D, GridMap, UPS)
├── perception/          # DepthEstimator, DynamicObstacleDetector, SensorManager
├── uncertainty/         # GaborFilterBank, PhaseMapExtractor, CoherenceMapComputer
├── fusion/              # SensorWeightComputer, FusionEngine, FusionPipeline
├── mapping/             # 2D/3D OccupancyGridMapper + Victim/Danger/Uncertainty maps
├── planner/             # global_planner/ (A*, RRT*, RegionPrioritizer) + local_planner/ (DWA)
└── tests/               # Unit and integration tests
```

---

## 15. Testing and Verification Results

- **Existing Tests:** Only `Uncertainity/segment_test.py` (offline image-grid script) and `__main__` blocks in `Gabor_filter.py`, `confidence_estimator.py`, and `detector.py` (webcam-dependent) exist. No `unittest` or `pytest` suites exist in any of the 5 directories.
- **Non-destructive Checks:** Attempted to run inline Python import checks for `fusion_1.fusion_pipeline` and `Uncertainity.Coherence_map`; both failed with `ModuleNotFoundError` because the directories are not installed as packages and `utils/` is empty.

---

## 16. Prioritized Development Roadmap

1. **Phase 1 (Bug Fixes):** Fix the 4 Critical/High bugs in `ups_vector.py`, `depth_estimator.py`, and `detector.py`.
2. **Phase 2 (Shared Interfaces):** Define clean dataclasses for `Pose2D/3D`, `Detection`, and `LocalMap` in `utils/` or `interfaces/`.
3. **Phase 3 (Mapper):** Build the 2D `OccupancyGridMapper` that projects depth/LiDAR + pose into `occupancy_grid`, `victim_map`, `danger_map`, `uncertainty_map`, and `coverage_map`.
4. **Phase 4 (Integration):** Connect `Mapper` → `planner/global_planner/GlobalPlanner` → `LocalPlanner (DWA)`.

