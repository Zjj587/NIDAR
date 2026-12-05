"""Frozen public STN and full IRNet; R raw, without point-cloud remapping."""
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .common import require_modern_torch, sha

STN_SHA = "fcb676e06bc54d8e5b1589152244fcec8ef51b9e2c879e5465849184ad7f75f4"
IRNET_SHA = "91a6d10ec82295606fd7bb26f860703d000808a2e3f8714ad1ee9e6cdfa5f14f"


class FrozenNidar:
    def __init__(self, nidar_root, weights_root, device="cuda"):
        require_modern_torch()
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        root, weights = Path(nidar_root).resolve(), Path(weights_root).resolve()
        sys.path.insert(0, str(root / "inference"))
        from src.models.checkpoint import load_checkpoint
        from src.models.stn_wrapper import STNWrapper
        from src.models.deep_intrinsic_net import DeepIntrinsicIntensityNet
        stn, irnet = weights / "stn/47.pth", weights / "irnet/epoch_010.pth"
        for path, expected in ((stn, STN_SHA), (irnet, IRNET_SHA)):
            if sha(path) != expected:
                raise ValueError("Unexpected frontend weight: " + path.name)
        self.device = torch.device(device)
        self.stn = STNWrapper(str(stn), image_shape=(384, 1248), device=device)
        # Kept identical to the retained BC frontend, not the generic demo resize.
        self.irnet = DeepIntrinsicIntensityNet(
            base_channels=32, intensity_head_type="deeplab", deeplab_base_channels=32,
            deeplab_output_stride=16, use_shading_for_intensity=False).to(self.device)
        saved = load_checkpoint(irnet)
        self.irnet.load_state_dict(saved["model_state_dict"], strict=True)
        self.irnet.eval()

    def __call__(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected RGB uint8")
        nir = self.stn.process_image(rgb, exp_ratio=0.5)
        x = torch.from_numpy(nir.copy()).float()[None, None].to(self.device) / 255
        x = F.interpolate(x, size=(640, 960), mode="bilinear", align_corners=False)
        with torch.no_grad():
            r, shading, intensity, recon = self.irnet(x)
        if not all(bool(torch.isfinite(y).all()) for y in (r, shading, intensity, recon)):
            raise ValueError("Non-finite frontend output")
        if float((recon - r * shading).abs().max()) > 1e-6:
            raise ValueError("Intrinsic identity failed")
        r = F.interpolate(r, size=nir.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return nir, (np.clip(r, 0, 1) * 255).astype(np.uint8)


def metadata(reference_p90):
    return dict(reference_p90=float(reference_p90), stn_sha256=STN_SHA, irnet_sha256=IRNET_SHA,
                stn_size=[384, 1248], irnet_size=[640, 960], exposure_ratio=0.5,
                signal="pseudo_nir_and_raw_R", feature_bank="rgb-depth-luma-nir-r-normalized_rgb-v1")
