import torch
import cv2
import numpy as np

from .da3_depth_estimator import DA3DepthEstimator, DEFAULT_DA3_MODEL_ID


class DepthEstimator:
    """
    Unified relative-depth estimator interface.
    Defaults to Depth Anything 3 Large (DA3-LARGE); MiDaS is retained as an
    optional legacy backend (`backend="midas"`).
    """

    def __init__(self, model_type=None, backend="da3", device=None):
        self.backend = backend.lower()
        self.last_is_degenerate = False

        if self.backend == "da3":
            model_id = model_type or DEFAULT_DA3_MODEL_ID
            self._da3 = DA3DepthEstimator(model_id=model_id, device=device)
        elif self.backend == "midas":
            midas_type = model_type or "MiDaS_small"
            print('[DepthEstimator]loading MiDaS model...')
            self.model=torch.hub.load("intel-isl/MiDaS", midas_type)
            self.model.eval()
            transforms=torch.hub.load("intel-isl/MiDaS", "transforms")
            self.transform =transforms.small_transform
            print("[DepthEstimator]Model ready")
        else:
            raise ValueError(f"Unsupported depth backend: {backend!r}. Use 'da3' or 'midas'.")

    def predict(self, bgr_image):
        """Predict uncalibrated relative depth map (same HxW as input). Not metric depth."""
        if self.backend == "da3":
            depth = self._da3.predict(bgr_image)
            self.last_is_degenerate = self._da3.last_is_degenerate
            return depth
        if not isinstance(bgr_image, np.ndarray) or bgr_image.size == 0 or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("bgr_image must be a non-empty (H, W, 3) numpy.ndarray")
        if not np.all(np.isfinite(bgr_image)):
            raise ValueError("bgr_image contains NaN or Inf values")

        rgb=cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        inp=self.transform(rgb)
        with torch.no_grad():
            depth =self.model(inp).squeeze().cpu().numpy()

        if not isinstance(depth, np.ndarray) or depth.size == 0 or depth.ndim != 2:
            raise ValueError(f"Invalid MiDaS depth output shape: {getattr(depth, 'shape', type(depth))}")
        if not np.all(np.isfinite(depth)):
            raise ValueError("MiDaS depth output contains NaN or Inf values")

        self.last_is_degenerate = bool(np.ptp(depth) < 1e-8)
        depth =cv2.resize(depth,(bgr_image.shape[1],bgr_image.shape[0]))
        return depth
    

