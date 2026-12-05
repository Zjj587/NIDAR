"""Train a matched BC policy or only the R residual; never select by rollout."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import new_output, policy_checkpoint, save_checkpoint, seed_all, sha, write_json
from .data import Windows, load_manifest
from .diagnostics import loss_curve
from .features import METHODS
from .models import make_model


def score(net, loader, device):
    total = count = 0
    net.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            total += float(((net(x.to(device)) - y.to(device)) ** 2).sum())
            count += y.numel()
    if not count or not np.isfinite(total):
        raise ValueError("Empty or non-finite validation score")
    return total / count


def state_digest(net):
    import hashlib
    h = hashlib.sha256()
    for name, tensor in net.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(args):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Positive epochs and batch size required")
    if args.threads < 1 or (args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0)):
        raise ValueError("Positive thread count and finite positive learning rate required")
    manifest = load_manifest(args.data)
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    net = make_model(args.method).to(device)
    mean, std = (np.asarray(manifest[k], np.float32) for k in ("action_mean", "action_std"))
    baseline_hash = base_state = None
    if args.method == "film_r_residual":
        if args.baseline is None:
            raise ValueError("R residual requires a frozen film_nir checkpoint")
        _, parent = policy_checkpoint(args.baseline)
        if parent["method"] != "film_nir" or parent["seed"] != args.seed:
            raise ValueError("Wrong parent method or seed")
        if parent["data_sha256"] != manifest["manifest_sha256"] or parent["preprocessing"] != manifest["preprocessing"]:
            raise ValueError("Parent must use the identical bank and frontend")
        for key, array in (("action_mean", mean), ("action_std", std)):
            if not np.array_equal(parent[key].numpy(), array):
                raise ValueError("Parent action scaling mismatch")
        net.policy.load_state_dict(parent["state_dict"], strict=True)
        baseline_hash, base_state = sha(args.baseline), state_digest(net.policy)
    elif args.baseline is not None:
        raise ValueError("--baseline is only for R residual")
    training = Windows(args.data, args.method, "train", manifest)
    validation = Windows(args.data, args.method, "validation", manifest)
    order = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, num_workers=0, generator=order)
    vloader = DataLoader(validation, batch_size=args.batch_size, num_workers=0)
    parameters = [p for p in net.parameters() if p.requires_grad]
    lr = args.lr if args.lr is not None else (1e-4 if baseline_hash else 3e-4)
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-5)
    output = new_output(args.output)
    history, best = [], float("inf")
    started = time.monotonic()
    config = dict(method=args.method, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  lr=lr, weight_decay=1e-5, anchor_weight=1.0, history=8, grad_clip=1.0,
                  data_sha256=manifest["manifest_sha256"], baseline_sha256=baseline_hash)
    write_json(output / "config.json", config)

    def checkpoint(epoch):
        return dict(format="nidar-bc-v1", method=args.method, seed=args.seed, epoch=epoch, history=8,
                    state_dict={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    action_mean=torch.from_numpy(mean.copy()), action_std=torch.from_numpy(std.copy()),
                    preprocessing=manifest["preprocessing"], data_sha256=manifest["manifest_sha256"],
                    train_demos=sorted({r["source_demo"] for r in training.rows}),
                    validation_demos=sorted({r["source_demo"] for r in validation.rows}),
                    baseline_sha256=baseline_hash, frozen_baseline_state_sha256=base_state,
                    optimizer=optimizer.state_dict(), loader_rng=order.get_state(), torch_rng=torch.get_rng_state(),
                    selection="minimum_validation_action_mse", training_config=config)

    for epoch in range(1, args.epochs + 1):
        net.train()
        total = bc_total = anchor_total = count = 0
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if baseline_hash:
                prediction, reference = net(x, return_reference=True)
                anchor = ((prediction - reference) ** 2).mean()
            else:
                prediction, anchor = net(x), torch.zeros((), device=device)
            bc = ((prediction - y) ** 2).mean()
            loss = bc + anchor
            if not bool(torch.isfinite(loss)):
                raise ValueError("Non-finite loss")
            loss.backward()
            if baseline_hash and any(p.grad is not None for p in net.policy.parameters()):
                raise AssertionError("Frozen NIR policy received gradients")
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            bc_total += float(bc.detach()) * len(x)
            anchor_total += float(anchor.detach()) * len(x)
            count += len(x)
        if baseline_hash and state_digest(net.policy) != base_state:
            raise AssertionError("Frozen policy changed")
        val = score(net, vloader, device)
        row = dict(epoch=epoch, train_loss=total/count, train_bc_mse=bc_total/count,
                   train_anchor_mse=anchor_total/count, val_normalized_mse=val)
        history.append(row)
        if val < best:
            best = val
            save_checkpoint(output / "best.pt", checkpoint(epoch))
        save_checkpoint(output / "last.pt", checkpoint(epoch))
        write_json(output / "history.json", history)
        write_json(output / "status.json", dict(state="running", **row))
        print(row, flush=True)
    loss_curve(history, output / "loss_curve.png")
    write_json(output / "status.json", dict(state="complete", epochs=args.epochs, best_validation_mse=best,
                                           elapsed_seconds=time.monotonic()-started))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    train(p.parse_args())


if __name__ == "__main__":
    main()
