# DA3-LARGE Depth Estimation Integration (`SURE-UAV`)

## 1. Selected Primary Depth Model
- **Model**: Depth Anything 3 Large (`depth-anything/DA3-LARGE`)
- **Repository**: https://github.com/ByteDance-Seed/Depth-Anything-3
- **Implementation**: [da3_depth_estimator.py](file:///C:/Drone_model/drone_model/perception/da3_depth_estimator.py) (`DA3DepthEstimator`), integrated as the default backend in [depth_estimator.py](file:///C:/Drone_model/drone_model/perception/depth_estimator.py) (`DepthEstimator(backend="da3")`). MiDaS remains available via `DepthEstimator(backend="midas")`.

## 2. Installation
```powershell
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
```

## 3. Input & Output Formats
- **Input**: BGR `uint8` `numpy.ndarray` of shape `(H, W, 3)` (converted internally to RGB).
- **Output**: `float32` `numpy.ndarray` of shape `(H, W)` containing **uncalibrated relative depth**.
- **Relative-depth limitation**: Values are **not** metric distance in metres. LiDAR remains the source of metric distance measurements.

## 4. Device & Performance Context
- Automatically selects `"cuda"` when `torch.cuda.is_available()` is `True`, otherwise `"cpu"` (configurable via `device=`).
- Model is loaded **once** in `__init__`, not per frame.
- Colab evaluation reference (not guaranteed onboard performance): `0.5187 s` average inference time, `1.9462 GB` peak GPU memory.

## 5. Running Tests
```powershell
# Lightweight unit tests (mocked, no checkpoint download)
python -m unittest tests.test_da3_depth_estimator -v

# Live checkpoint test (requires depth_anything_3 installed + network)
$env:SURE_UAV_RUN_LIVE_DA3="1"; python -m unittest tests.test_da3_depth_estimator -v
```
