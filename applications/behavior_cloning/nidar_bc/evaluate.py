"""Offline action error, not manipulation success rate."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import new_output, policy_checkpoint, sha, write_json
from .data import Windows, load_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    manifest = load_manifest(a.data)
    net, payload = policy_checkpoint(a.checkpoint, a.device)
    if payload["preprocessing"] != manifest["preprocessing"]:
        raise ValueError("Evaluation must reuse the training frontend/normalization")
    ds = Windows(a.data, payload["method"], a.split, manifest)
    used = set(payload.get("train_demos", []))
    if a.split == "test":
        used.update(payload.get("validation_demos", []))
    if any(r["source_demo"] in used for r in ds.rows):
        raise ValueError("Evaluation source demos overlap development data")
    mean, std = (payload[k].to(a.device) for k in ("action_mean", "action_std"))
    output = new_output(a.output)
    predictions, targets = [], []
    with torch.no_grad():
        for x, _, action in DataLoader(ds, batch_size=16):
            pred = net(x.to(a.device)) * std + mean
            predictions.append(pred.cpu().numpy())
            targets.append(action.numpy())
    pred, gt = np.concatenate(predictions), np.concatenate(targets)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite policy prediction")
    np.savez_compressed(output / "actions.npz", predicted=pred, target=gt)
    write_json(output / "metrics.json", dict(metric="offline_action_error",
        mae=float(np.abs(pred-gt).mean()), mse=float(((pred-gt)**2).mean()),
        frames=len(gt), split=a.split, checkpoint_sha256=sha(a.checkpoint),
        data_sha256=manifest["manifest_sha256"], no_rollout_success_claim=True))


if __name__ == "__main__":
    main()
