"""Train the recogniser. Usage: python -m kannada_ocr.train --config configs/synthetic.json"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .decode import greedy
from .imaging import normalise_line
from .metrics import error_rates
from .model import CRNN
from .synth import Sample, SynthDataset, TextSource, collate, evaluation_scans

ROOT = Path(__file__).resolve().parents[2]


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def ctc_loss(logp: torch.Tensor, steps: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor):
    """Mean per-character CTC loss for B x T x classes log-probabilities."""
    labels = labels.to(logp.device)
    return nn.functional.ctc_loss(logp.transpose(0, 1), labels, steps, lengths, zero_infinity=True)


@torch.no_grad()
def predict(model: CRNN, samples: list[Sample], device: torch.device, batch: int = 32) -> list[str]:
    model.eval()
    out = [""] * len(samples)
    order = sorted(range(len(samples)), key=lambda i: samples[i].image.shape[1])
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        images, steps, _, _ = collate([samples[i] for i in idx])
        logp = model(images.to(device)).cpu().numpy()
        for row, i in enumerate(idx):
            out[i] = greedy(logp[row, : steps[row]])[0]
    return out


def set_training_mode(model: CRNN, freeze_batchnorm: bool) -> None:
    """Fine-tuning alternates all-real and all-synthetic batches, and BatchNorm's running averages follow
    whichever came last. `freeze_batchnorm` keeps the averages of the synthetic stage instead. Tried, and
    not used for the shipped model: it was better on synthetic text and worse on real words (README)."""
    model.train()
    if freeze_batchnorm:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


def validate(model: CRNN, sets: dict[str, list[Sample]], device: torch.device) -> dict[str, dict]:
    result = {}
    for name, samples in sets.items():
        hyps = predict(model, samples, device)
        result[name] = error_rates((s.text, h) for s, h in zip(samples, hyps, strict=True))
    return result


def save_checkpoint(path: Path, model: CRNN, optimiser, step: int, config: dict, elapsed: float) -> None:
    """Write to a temporary name first, so a crash mid-write cannot destroy the previous checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "step": step,
            "config": config,
            "elapsed": elapsed,
        },
        tmp,
    )
    tmp.replace(path)


def load_model(path: Path, device: torch.device | str = "cpu") -> CRNN:
    state = torch.load(path, map_location=device, weights_only=True)
    model = CRNN(state["config"]["hidden"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def learning_rate(step: int, progress: float, peak: float, warmup: int) -> float:
    """Linear warm-up, then cosine decay to 2% of the peak as `progress` goes from 0 to 1."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def build_batches(config: dict):
    """The training stream: synthetic only, or synthetic mixed with real word images."""
    source = TextSource.from_dir(ROOT / "data" / "text", kannada_share=config["kannada_share"])
    dataset = SynthDataset(source, config["batch_size"], config["seed"])
    if config.get("real_share"):
        from .mozhi import MixedDataset, read_split, tuning_split

        real, _ = tuning_split(read_split("val"))
        dataset = MixedDataset(dataset, real, config["real_share"], config["seed"])
    return torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=config["workers"], prefetch_factor=8
    )


def validation_sets(n: int) -> dict[str, list[Sample]]:
    """Validation text in *training* fonts. Held-out fonts and real scans are not looked at here."""
    sets = {}
    for i, script in enumerate(("kn", "en")):
        lines = (ROOT / "data" / "text" / f"val.{script}.txt").read_text().splitlines()[:n]
        scans = evaluation_scans(lines, "train", script, seed=100 + i)
        sets[script] = [Sample(normalise_line(gray), text) for text, gray in scans]
    return sets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    config = json.loads(args.config.read_text())
    run = ROOT / "runs" / config["name"]
    run.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])

    model = CRNN(config["hidden"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    step, elapsed_before = 0, 0.0
    if args.resume:
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        step, elapsed_before = state["step"], state["elapsed"]
        config["seed"] += step  # new data stream, not a replay of the samples already seen
    elif config.get("init_from"):
        state = torch.load(ROOT / config["init_from"], map_location=device, weights_only=True)
        model.load_state_dict(state["model"])

    params = sum(p.numel() for p in model.parameters())
    header = {
        "config": config,
        "params": params,
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    log = open(run / "log.jsonl", "a", encoding="utf-8")  # noqa: SIM115 - open for the whole run

    def emit(record: dict) -> None:
        line = json.dumps(record)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    emit(header)
    val = validation_sets(config["val_lines"])
    start = time.monotonic()
    losses: list[float] = []
    stop = False
    frozen = config.get("freeze_batchnorm", False)
    set_training_mode(model, frozen)
    for images, steps, labels, lengths in build_batches(config):
        # Whichever budget runs out first, steps or minutes, the decay ends with it.
        elapsed = elapsed_before + time.monotonic() - start
        progress = max(step / config["steps"], elapsed / (config["max_minutes"] * 60))
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, progress, config["lr"], config["warmup"])
        loss = ctc_loss(model(images.to(device)), steps, labels, lengths)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        losses.append(loss.item())
        step += 1
        elapsed = elapsed_before + time.monotonic() - start
        stop = step >= config["steps"] or elapsed > config["max_minutes"] * 60
        if step % 100 == 0:
            emit({"step": step, "loss": round(float(np.mean(losses)), 4), "min": round(elapsed / 60, 2)})
            losses.clear()
        if step % config["val_every"] == 0 or stop:
            emit({"step": step, "val": validate(model, val, device)})
            set_training_mode(model, frozen)
            save_checkpoint(run / "last.pt", model, optimiser, step, config, elapsed)
        if stop:
            break
    emit({"done": step, "minutes": round((elapsed_before + time.monotonic() - start) / 60, 2)})
    log.close()


if __name__ == "__main__":
    main()
