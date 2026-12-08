import torch
import cv2
import numpy as np

class DepthEstimator:
    def __init__(self, model_type="MiDaS_small"):
        print('[DepthEstimator]loading MiDaS model...')
        self.model=torch.hub.load("intel-isl/MiDaS",model_type)
        self.model.eval()
        transforms=torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform =transforms.small_transform
        print("[DepthEstimator]Model ready")

    def predict(self, bgr_image):
        """Predict uncalibrated relative depth map (same HxW as input). Not metric depth."""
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
    

