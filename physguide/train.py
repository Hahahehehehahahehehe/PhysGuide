"""Single-device reference training with the paper's balanced eight-task objective."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile

import torch

from .data import file_sha256, load_probes, read_index
from .estimator import build_model, config, IMAGENET_SHA256, tensors
from .frames import policy_sha256, VERSION
from .tasks import TASKS


def atomic_save(value, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
    try:
        torch.save(value, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def get_batch(row, root, device):
    obs = tensors(load_probes(row, root, verify=False), device)
    target = torch.tensor(
        [[row["labels"][p] for p in TASKS[row["task"]]["properties"]]],
        device=device,
        dtype=torch.float32,
    )
    return obs, target


def train_epoch(model, groups, root, device, optimizer, epoch, rng):
    model.train()
    model.set_epoch(epoch)
    shuffled = {task: rng.sample(rows, len(rows)) for task, rows in groups.items()}
    for index in range(len(next(iter(shuffled.values())))):
        optimizer.zero_grad(set_to_none=True)
        for task in rng.sample(list(TASKS), len(TASKS)):
            probes, target = get_batch(shuffled[task][index], root, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                prediction = model(task, probes)
                loss = model.heads[task].loss(prediction, target)
            (loss / len(TASKS)).backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), model.config["training"]["gradient_clip"], error_if_nonfinite=True
        )
        optimizer.step()


@torch.inference_mode()
def evaluate(model, rows, root, device):
    model.eval()
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        task = row["task"]
        obs, target = get_batch(row, root, device)
        pred = model(task, obs)
        loss = model.heads[task].loss(pred, target).item()
        if not math.isfinite(loss):
            raise ValueError(f"Nonfinite validation loss for {row['id']}")
        groups[task][row["group_id"]].append(loss)
    per_task = {
        task: statistics.mean(statistics.mean(g) for g in groups[task].values()) for task in TASKS
    }
    return statistics.mean(per_task.values()), per_task


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index", required=True, type=Path)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument(
        "--imagenet", required=True, type=Path, help="ResNet-18 IMAGENET1K_V1 state dict"
    )
    cli.add_argument("--out", required=True, type=Path, help="new directory for this training run")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--epochs", type=int)
    args = cli.parse_args()
    settings = config()
    training = settings["training"]
    end = settings["end_epoch"] if args.epochs is None else args.epochs
    if end < 1 or end > settings["end_epoch"]:
        cli.error("epochs must be in the configured training range")
    device = torch.device(args.device)
    seed = training["seeds"][0]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    rows = read_index(args.index)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    groups = {task: [r for r in train if r["task"] == task] for task in TASKS}
    sizes = {len(group) for group in groups.values()}
    if len(sizes) != 1 or min(sizes) < 2 or {r["task"] for r in val} != set(TASKS):
        cli.error("Balanced training episodes and validation data for all eight tasks are required")
    if file_sha256(args.imagenet) != IMAGENET_SHA256:
        cli.error("ImageNet initialization hash mismatch")
    from .data import checked_path

    for row in rows:
        for entry in row["inputs"].values():
            checked_path(args.root, entry)
    args.out.mkdir(parents=True, exist_ok=False)
    model = build_model()
    model.initialize_images(torch.load(args.imagenet, map_location="cpu", weights_only=True))
    markers = [
        (row, tensors(load_probes(row, args.root, markers_only=True, verify=False), "cpu"))
        for row in train
    ]
    model.fit_statistics(markers)
    del markers
    model.to(device)
    backbone, other = [], []
    for name, param in model.named_parameters():
        (backbone if ".rgb.layers." in name or ".flow.layers." in name else other).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": other, "lr": training["learning_rate"]},
            {"params": backbone, "lr": training["backbone_learning_rate"]},
        ],
        betas=tuple(training["betas"]),
        eps=training["epsilon"],
        weight_decay=training["weight_decay"],
    )

    def factor(index):
        warmup = training["warmup_epochs"]
        if index < warmup:
            return (index + 1) / warmup
        progress = min(1.0, (index - warmup) / (training["max_epochs"] - warmup))
        return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    best = math.inf
    best_epoch = 0
    for epoch in range(1, end + 1):
        train_epoch(model, groups, args.root, device, optimizer, epoch, rng)
        score, per_task = evaluate(model, val, args.root, device)
        if score < best:
            best, best_epoch = score, epoch
            atomic_save(
                {
                    "format": "physguide-global-v1",
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "score": score,
                    "input_policy": VERSION,
                    "frame_policy_sha256": policy_sha256(),
                },
                args.out / "best.pt",
            )
        item = {
            "epoch": epoch,
            "macro_validation_loss": score,
            "per_task": per_task,
            "best_epoch": best_epoch,
        }
        with (args.out / "history.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(item, allow_nan=False), file=stream)
        print(json.dumps(item), flush=True)
        scheduler.step()
        if epoch - best_epoch >= training["early_stopping_patience"]:
            break


if __name__ == "__main__":
    main()
