#!/usr/bin/env python3
"""Train the supervised policy/value baseline from JSONL dataset shards."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import shutil
import sys
import time
from collections.abc import Callable, Sized
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import yaml  # type: ignore[import-untyped]
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset
from tqdm.auto import tqdm

from mcchess.data import SupervisedChessDataset, SupervisedTensorCacheDataset
from mcchess.model import PolicyValueResNet, ResNetConfig, get_model_preset, policy_value_loss

SchedulerName = Literal["none", "cosine"]
_NORM_MODULE_TYPES = (
    torch.nn.BatchNorm1d,
    torch.nn.BatchNorm2d,
    torch.nn.BatchNorm3d,
    torch.nn.GroupNorm,
    torch.nn.LayerNorm,
    torch.nn.InstanceNorm1d,
    torch.nn.InstanceNorm2d,
    torch.nn.InstanceNorm3d,
)


@dataclass(frozen=True)
class SupervisedTrainConfig:
    train_path: str
    output_dir: str
    val_path: str | None = None
    train_cache_dir: str | None = None
    val_cache_dir: str | None = None
    dataset_manifest_path: str | None = None
    seed: int = 0
    device: str = "auto"
    batch_size: int = 64
    epochs: int = 1
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    exclude_norm_bias_from_weight_decay: bool = False
    value_weight: float = 1.0
    lr_scheduler: SchedulerName = "none"
    warmup_steps: int = 0
    min_learning_rate: float = 0.0
    num_workers: int = 0
    log_every_steps: int = 20
    resume_from_checkpoint: str | None = None
    model_preset: str | None = None
    model: ResNetConfig | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.max_train_samples is not None and self.max_train_samples <= 0:
            raise ValueError("max_train_samples must be positive when set")
        if self.max_val_samples is not None and self.max_val_samples <= 0:
            raise ValueError("max_val_samples must be positive when set")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if not isinstance(self.exclude_norm_bias_from_weight_decay, bool):
            raise ValueError("exclude_norm_bias_from_weight_decay must be a boolean")
        if self.value_weight < 0:
            raise ValueError("value_weight must be non-negative")
        if self.lr_scheduler not in ("none", "cosine"):
            raise ValueError("lr_scheduler must be 'none' or 'cosine'")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.min_learning_rate < 0:
            raise ValueError("min_learning_rate must be non-negative")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate must not exceed learning_rate")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if self.log_every_steps < 0:
            raise ValueError("log_every_steps must be non-negative")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_total_loss: float
    train_policy_loss: float
    train_value_loss: float
    val_total_loss: float | None
    val_policy_loss: float | None
    val_value_loss: float | None
    elapsed_seconds: float


@dataclass(frozen=True)
class BatchMetrics:
    epoch: int
    step: int
    global_step: int
    epoch_samples_seen: int
    train_total_loss: float
    train_policy_loss: float
    train_value_loss: float
    running_train_total_loss: float
    running_train_policy_loss: float
    running_train_value_loss: float
    elapsed_seconds: float


@dataclass(frozen=True)
class LearningRateSchedule:
    """Step-based learning-rate schedule used by the supervised trainer."""

    name: SchedulerName
    base_learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    total_steps: int

    def learning_rate_for_step(self, step: int) -> float:
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if step <= 0:
            raise ValueError("step must be positive")
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return self.base_learning_rate * step / self.warmup_steps
        if self.name == "none":
            return self.base_learning_rate

        decay_steps = max(1, self.total_steps - self.warmup_steps)
        decay_step = min(max(0, step - self.warmup_steps), decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_step / decay_steps))
        return self.min_learning_rate + (
            self.base_learning_rate - self.min_learning_rate
        ) * cosine


@dataclass(frozen=True)
class ResumeState:
    """State restored from a supervised training checkpoint."""

    epoch: int
    global_step: int
    optimizer_restored: bool
    shuffle_restored: bool


def load_config(path: str | Path) -> SupervisedTrainConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")

    model_raw = raw.pop("model", None)
    model_preset_raw = raw.pop("model_preset", None)
    model_config = _resolve_model_config(model_raw, model_preset_raw)
    return SupervisedTrainConfig(
        **raw,
        model_preset=model_preset_raw if isinstance(model_preset_raw, str) else None,
        model=model_config,
    )


def _resolve_model_config(model_raw: object, model_preset_raw: object) -> ResNetConfig:
    if model_raw is not None and model_preset_raw is not None:
        raise ValueError("set either model or model_preset, not both")
    if model_preset_raw is not None:
        if not isinstance(model_preset_raw, str):
            raise ValueError("model_preset must be a string")
        return get_model_preset(model_preset_raw).config
    if model_raw is None:
        return ResNetConfig()
    if not isinstance(model_raw, dict):
        raise ValueError("model must be a YAML mapping")
    return ResNetConfig(**model_raw)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def limited_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    dataset_size = len(cast(Sized, dataset))
    if max_samples is None or max_samples >= dataset_size:
        return dataset
    return Subset(dataset, range(max_samples))


def make_dataset(path: str | Path, cache_dir: str | Path | None = None) -> Dataset:
    """Create the supervised dataset, preferring a precomputed cache when set."""

    if cache_dir is not None:
        return SupervisedTensorCacheDataset(cache_dir)
    return SupervisedChessDataset(path)


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool = False,
    sampler_generator: torch.Generator | None = None,
) -> DataLoader:
    sampler = None
    if shuffle:
        if sampler_generator is None:
            sampler_generator = torch.Generator().manual_seed(seed)
        sampler = RandomSampler(dataset, generator=sampler_generator)

    # Restarting workers can consume a loader seed without changing sample order.
    worker_generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=worker_generator,
    )


def make_optimizer(
    model: torch.nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    exclude_norm_bias_from_weight_decay: bool,
) -> torch.optim.Optimizer:
    """Build AdamW, optionally excluding normalization and bias params from decay."""

    if not exclude_norm_bias_from_weight_decay:
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_parameter_ids: set[int] = set()
    for module in model.modules():
        is_norm = isinstance(module, _NORM_MODULE_TYPES)
        for name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            parameter_id = id(parameter)
            if parameter_id in seen_parameter_ids:
                raise RuntimeError(
                    f"parameter {name} was assigned to multiple optimizer groups"
                )
            seen_parameter_ids.add(parameter_id)
            if is_norm or name.endswith("bias") or parameter.ndim <= 1:
                no_decay_params.append(parameter)
            else:
                decay_params.append(parameter)

    expected_parameter_count = sum(
        1 for parameter in model.parameters() if parameter.requires_grad
    )
    if len(seen_parameter_ids) != expected_parameter_count:
        raise RuntimeError("not all trainable parameters were assigned to optimizer groups")

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(param_groups, lr=learning_rate)


def make_learning_rate_schedule(
    config: SupervisedTrainConfig,
    *,
    steps_per_epoch: int,
) -> LearningRateSchedule:
    return LearningRateSchedule(
        name=config.lr_scheduler,
        base_learning_rate=config.learning_rate,
        min_learning_rate=config.min_learning_rate,
        warmup_steps=config.warmup_steps,
        total_steps=steps_per_epoch * config.epochs,
    )


def set_optimizer_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def train_one_epoch(
    model: PolicyValueResNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    value_weight: float,
    *,
    epoch: int,
    log_every_steps: int,
    global_step_start: int = 0,
    lr_schedule: LearningRateSchedule | None = None,
    batch_metrics_callback: Callable[[BatchMetrics], None] | None = None,
) -> tuple[float, float, float, int]:
    model.train()
    total_loss = 0.0
    policy_loss = 0.0
    value_loss = 0.0
    total_samples = 0
    global_step = global_step_start
    epoch_start = time.perf_counter()
    progress = tqdm(
        loader,
        desc=f"epoch {epoch:03d} train",
        dynamic_ncols=True,
        unit="batch",
    )

    non_blocking = device.type == "cuda"
    for step, batch in enumerate(progress, start=1):
        board = batch["board"].to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        policy_index = batch["policy_index"].to(device, non_blocking=non_blocking)
        value_target = batch["value"].to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)
        policy_logits, value = model(board)
        losses = policy_value_loss(
            policy_logits,
            value,
            policy_index,
            value_target,
            value_weight=value_weight,
        )
        losses.total.backward()
        next_global_step = global_step + 1
        if lr_schedule is not None:
            set_optimizer_learning_rate(
                optimizer,
                lr_schedule.learning_rate_for_step(next_global_step),
            )
        optimizer.step()

        batch_size = int(board.shape[0])
        total_samples += batch_size
        total_loss += losses.total.item() * batch_size
        policy_loss += losses.policy.item() * batch_size
        value_loss += losses.value.item() * batch_size
        global_step = next_global_step

        if log_every_steps == 0 or step % log_every_steps == 0 or step == len(loader):
            running_total = total_loss / total_samples
            running_policy = policy_loss / total_samples
            running_value = value_loss / total_samples
            progress.set_postfix(
                total=f"{losses.total.item():.4f}",
                policy=f"{losses.policy.item():.4f}",
                value=f"{losses.value.item():.4f}",
            )
            if batch_metrics_callback is not None:
                batch_metrics_callback(
                    BatchMetrics(
                        epoch=epoch,
                        step=step,
                        global_step=global_step,
                        epoch_samples_seen=total_samples,
                        train_total_loss=losses.total.item(),
                        train_policy_loss=losses.policy.item(),
                        train_value_loss=losses.value.item(),
                        running_train_total_loss=running_total,
                        running_train_policy_loss=running_policy,
                        running_train_value_loss=running_value,
                        elapsed_seconds=time.perf_counter() - epoch_start,
                    )
                )

    return (
        total_loss / total_samples,
        policy_loss / total_samples,
        value_loss / total_samples,
        global_step,
    )


@torch.no_grad()
def evaluate(
    model: PolicyValueResNet,
    loader: DataLoader,
    device: torch.device,
    value_weight: float,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    policy_loss = 0.0
    value_loss = 0.0
    total_samples = 0
    progress = tqdm(
        loader,
        desc="validation",
        dynamic_ncols=True,
        unit="batch",
    )

    non_blocking = device.type == "cuda"
    for batch in progress:
        board = batch["board"].to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        policy_index = batch["policy_index"].to(device, non_blocking=non_blocking)
        value_target = batch["value"].to(device, non_blocking=non_blocking)
        policy_logits, value = model(board)
        losses = policy_value_loss(
            policy_logits,
            value,
            policy_index,
            value_target,
            value_weight=value_weight,
        )

        batch_size = int(board.shape[0])
        total_samples += batch_size
        total_loss += losses.total.item() * batch_size
        policy_loss += losses.policy.item() * batch_size
        value_loss += losses.value.item() * batch_size
        progress.set_postfix(
            total=f"{losses.total.item():.4f}",
            policy=f"{losses.policy.item():.4f}",
            value=f"{losses.value.item():.4f}",
        )

    return (
        total_loss / total_samples,
        policy_loss / total_samples,
        value_loss / total_samples,
    )


def json_ready_config(config: SupervisedTrainConfig, device: torch.device) -> dict[str, Any]:
    data = asdict(config)
    data["model"] = asdict(config.model or ResNetConfig())
    data["resolved_device"] = str(device)
    return data


def write_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, sort_keys=True) + "\n")


def build_checkpoint(
    model: PolicyValueResNet,
    model_config: ResNetConfig,
    optimizer: torch.optim.Optimizer,
    config: SupervisedTrainConfig,
    device: torch.device,
    *,
    epoch: int,
    global_step: int,
    sampler_generator: torch.Generator,
    metrics: EpochMetrics,
    saved_at: str,
    completed_at: str | None,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": asdict(model_config),
        "train_config": json_ready_config(config, device),
        "epoch": epoch,
        "global_step": global_step,
        "train_sampler_state": sampler_generator.get_state(),
        "metrics": asdict(metrics),
        "saved_at": saved_at,
        "completed_at": completed_at,
    }


def save_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def load_epoch_metrics(path: Path) -> list[EpochMetrics]:
    if not path.exists():
        return []
    return [
        EpochMetrics(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_batch_metrics(path: Path) -> list[BatchMetrics]:
    if not path.exists():
        return []
    return [
        BatchMetrics(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_resume_state(
    checkpoint_path: str | Path,
    *,
    model: PolicyValueResNet,
    model_config: ResNetConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps_per_epoch: int,
    sampler_generator: torch.Generator,
) -> ResumeState:
    path = Path(checkpoint_path)
    raw = torch.load(path, map_location=device)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a checkpoint dictionary")

    raw_model_config = raw.get("model_config")
    if not isinstance(raw_model_config, dict):
        raise ValueError(f"{path} missing model_config")
    checkpoint_model_config = ResNetConfig(**raw_model_config)
    if checkpoint_model_config != model_config:
        raise ValueError(
            f"{path} model_config does not match the current training config"
        )

    state_dict = raw.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"{path} missing model_state_dict")
    model.load_state_dict(cast(dict[str, torch.Tensor], state_dict))

    optimizer_restored = False
    optimizer_state = raw.get("optimizer_state_dict")
    if isinstance(optimizer_state, dict):
        try:
            optimizer.load_state_dict(optimizer_state)
            optimizer_restored = True
        except ValueError as exc:
            print(
                f"warning: optimizer state from {path} was not restored: {exc}",
                file=sys.stderr,
            )

    epoch_raw = raw.get("epoch")
    if not isinstance(epoch_raw, int):
        raise ValueError(f"{path} missing integer epoch")
    global_step_raw = raw.get("global_step")
    global_step = (
        global_step_raw
        if isinstance(global_step_raw, int)
        else epoch_raw * steps_per_epoch
    )
    shuffle_restored = "train_sampler_state" in raw
    if shuffle_restored:
        sampler_state = raw["train_sampler_state"]
        if not isinstance(sampler_state, torch.Tensor):
            raise ValueError(f"{path} contains an invalid train_sampler_state")
        try:
            sampler_generator.set_state(sampler_state.cpu())
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"{path} contains an invalid train_sampler_state") from exc
    else:
        print(
            f"warning: {path} has no training shuffle state; starting a new seeded shuffle",
            file=sys.stderr,
        )
    return ResumeState(
        epoch=epoch_raw,
        global_step=global_step,
        optimizer_restored=optimizer_restored,
        shuffle_restored=shuffle_restored,
    )


def write_loss_svg(metrics: list[EpochMetrics], output_path: Path) -> None:
    """Write a small dependency-free SVG line chart for train/validation loss."""

    width = 820
    height = 460
    margin_left = 70
    margin_right = 28
    margin_top = 30
    margin_bottom = 60
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    train_values = [metric.train_total_loss for metric in metrics]
    val_values = [metric.val_total_loss for metric in metrics if metric.val_total_loss is not None]
    all_values = train_values + val_values
    min_loss = min(all_values)
    max_loss = max(all_values)
    if min_loss == max_loss:
        min_loss -= 0.5
        max_loss += 0.5
    loss_padding = (max_loss - min_loss) * 0.08
    min_loss -= loss_padding
    max_loss += loss_padding

    def x_for(index: int) -> float:
        if len(metrics) == 1:
            return margin_left + plot_width / 2
        return margin_left + (index / (len(metrics) - 1)) * plot_width

    def y_for(loss: float) -> float:
        fraction = (loss - min_loss) / (max_loss - min_loss)
        return margin_top + (1.0 - fraction) * plot_height

    def points(values: list[float]) -> str:
        return " ".join(f"{x_for(index):.1f},{y_for(value):.1f}" for index, value in enumerate(values))

    y_ticks = 5
    grid_lines = []
    for tick in range(y_ticks + 1):
        fraction = tick / y_ticks
        loss = max_loss - fraction * (max_loss - min_loss)
        y = margin_top + fraction * plot_height
        grid_lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" '
            f'y2="{y:.1f}" stroke="#e5e7eb" />'
        )
        grid_lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="12" fill="#374151">{loss:.2f}</text>'
        )

    x_labels = []
    for index, metric in enumerate(metrics):
        if index == 0 or index == len(metrics) - 1 or metric.epoch % 5 == 0:
            x = x_for(index)
            x_labels.append(
                f'<text x="{x:.1f}" y="{height - 28}" text-anchor="middle" '
                f'font-size="12" fill="#374151">{metric.epoch}</text>'
            )

    val_polyline = ""
    if val_values:
        val_polyline = (
            f'<polyline points="{points(val_values)}" fill="none" stroke="#dc2626" '
            f'stroke-width="3" stroke-linejoin="round" stroke-linecap="round" />'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="{width / 2:.1f}" y="22" text-anchor="middle" font-size="16" font-family="Arial, sans-serif" fill="#111827">Supervised Tiny Loss Curve</text>
  <g font-family="Arial, sans-serif">
    {"".join(grid_lines)}
    <line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#111827" />
    <line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#111827" />
    {"".join(x_labels)}
    <text x="{width / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="13" fill="#111827">Epoch</text>
    <text x="18" y="{height / 2:.1f}" transform="rotate(-90 18 {height / 2:.1f})" text-anchor="middle" font-size="13" fill="#111827">Total loss</text>
    <polyline points="{points(train_values)}" fill="none" stroke="#2563eb" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" />
    {val_polyline}
    <rect x="{width - 205}" y="42" width="160" height="52" fill="#ffffff" stroke="#d1d5db" />
    <line x1="{width - 190}" y1="62" x2="{width - 158}" y2="62" stroke="#2563eb" stroke-width="3" />
    <text x="{width - 148}" y="66" font-size="12" fill="#111827">train total</text>
    <line x1="{width - 190}" y1="82" x2="{width - 158}" y2="82" stroke="#dc2626" stroke-width="3" />
    <text x="{width - 148}" y="86" font-size="12" fill="#111827">val total</text>
  </g>
</svg>
'''
    write_text_atomic(output_path, svg)


def write_batch_loss_svg(
    batch_metrics: list[BatchMetrics],
    epoch_metrics: list[EpochMetrics],
    output_path: Path,
) -> None:
    """Write train loss by logged batch, with validation markers at epoch ends."""

    if not batch_metrics:
        return

    width = 920
    height = 500
    margin_left = 78
    margin_right = 28
    margin_top = 34
    margin_bottom = 68
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    batch_values = [metric.train_total_loss for metric in batch_metrics]
    running_values = [metric.running_train_total_loss for metric in batch_metrics]
    last_step_by_epoch = {metric.epoch: metric.global_step for metric in batch_metrics}
    val_points = [
        (last_step_by_epoch[metric.epoch], metric.val_total_loss)
        for metric in epoch_metrics
        if metric.val_total_loss is not None and metric.epoch in last_step_by_epoch
    ]
    val_values = [value for _, value in val_points]
    all_values = batch_values + running_values + val_values
    min_loss = min(all_values)
    max_loss = max(all_values)
    if min_loss == max_loss:
        min_loss -= 0.5
        max_loss += 0.5
    loss_padding = (max_loss - min_loss) * 0.08
    min_loss -= loss_padding
    max_loss += loss_padding

    min_step = batch_metrics[0].global_step
    max_step = batch_metrics[-1].global_step

    def x_for(global_step: int) -> float:
        if min_step == max_step:
            return margin_left + plot_width / 2
        fraction = (global_step - min_step) / (max_step - min_step)
        return margin_left + fraction * plot_width

    def y_for(loss: float) -> float:
        fraction = (loss - min_loss) / (max_loss - min_loss)
        return margin_top + (1.0 - fraction) * plot_height

    def points(values: list[float]) -> str:
        return " ".join(
            f"{x_for(metric.global_step):.1f},{y_for(value):.1f}"
            for metric, value in zip(batch_metrics, values)
        )

    grid_lines = []
    y_ticks = 5
    for tick in range(y_ticks + 1):
        fraction = tick / y_ticks
        loss = max_loss - fraction * (max_loss - min_loss)
        y = margin_top + fraction * plot_height
        grid_lines.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" '
            f'y2="{y:.1f}" stroke="#e5e7eb" />'
        )
        grid_lines.append(
            f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="12" fill="#374151">{loss:.2f}</text>'
        )

    x_labels = [(batch_metrics[0].global_step, str(batch_metrics[0].global_step))]
    for epoch, global_step in sorted(last_step_by_epoch.items()):
        x_labels.append((global_step, f"e{epoch}"))
    x_label_svg = []
    seen_steps: set[int] = set()
    for global_step, label in x_labels:
        if global_step in seen_steps:
            continue
        seen_steps.add(global_step)
        x = x_for(global_step)
        x_label_svg.append(
            f'<text x="{x:.1f}" y="{height - 30}" text-anchor="middle" '
            f'font-size="12" fill="#374151">{label}</text>'
        )

    val_marker_svg = "".join(
        f'<circle cx="{x_for(global_step):.1f}" cy="{y_for(value):.1f}" r="4.2" '
        f'fill="#dc2626" />'
        for global_step, value in val_points
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="{width / 2:.1f}" y="22" text-anchor="middle" font-size="16" font-family="Arial, sans-serif" fill="#111827">Supervised Batch Loss Curve</text>
  <g font-family="Arial, sans-serif">
    {"".join(grid_lines)}
    <line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#111827" />
    <line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#111827" />
    {"".join(x_label_svg)}
    <text x="{width / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="13" fill="#111827">Logged train step</text>
    <text x="18" y="{height / 2:.1f}" transform="rotate(-90 18 {height / 2:.1f})" text-anchor="middle" font-size="13" fill="#111827">Total loss</text>
    <polyline points="{points(batch_values)}" fill="none" stroke="#93c5fd" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round" />
    <polyline points="{points(running_values)}" fill="none" stroke="#2563eb" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" />
    {val_marker_svg}
    <rect x="{width - 225}" y="42" width="188" height="74" fill="#ffffff" stroke="#d1d5db" />
    <line x1="{width - 210}" y1="62" x2="{width - 178}" y2="62" stroke="#93c5fd" stroke-width="2" />
    <text x="{width - 168}" y="66" font-size="12" fill="#111827">batch train total</text>
    <line x1="{width - 210}" y1="84" x2="{width - 178}" y2="84" stroke="#2563eb" stroke-width="3" />
    <text x="{width - 168}" y="88" font-size="12" fill="#111827">running train total</text>
    <circle cx="{width - 194}" cy="104" r="4.2" fill="#dc2626" />
    <text x="{width - 168}" y="108" font-size="12" fill="#111827">epoch val total</text>
  </g>
</svg>
'''
    write_text_atomic(output_path, svg)


def run_training(
    config_path: str | Path,
    *,
    resume_from_checkpoint: str | Path | None = None,
) -> Path:
    config_path = Path(config_path)
    config = load_config(config_path)
    if resume_from_checkpoint is not None:
        config = replace(config, resume_from_checkpoint=str(resume_from_checkpoint))
    device = resolve_device(config.device)
    set_seed(config.seed)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, output_dir / "config.yaml")

    train_dataset = limited_dataset(
        make_dataset(config.train_path, config.train_cache_dir),
        config.max_train_samples,
    )
    val_dataset = (
        limited_dataset(
            make_dataset(config.val_path, config.val_cache_dir),
            config.max_val_samples,
        )
        if config.val_path
        else None
    )

    sampler_generator = torch.Generator().manual_seed(config.seed)
    train_loader = make_loader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        sampler_generator=sampler_generator,
    )
    val_loader = (
        make_loader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            seed=config.seed,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
        )
        if val_dataset is not None
        else None
    )

    model_config = config.model or ResNetConfig()
    model = PolicyValueResNet(model_config).to(device)
    optimizer = make_optimizer(
        model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        exclude_norm_bias_from_weight_decay=config.exclude_norm_bias_from_weight_decay,
    )
    lr_schedule = make_learning_rate_schedule(config, steps_per_epoch=len(train_loader))

    status_path = output_dir / "status.json"
    final_checkpoint_path = output_dir / "checkpoint.pt"
    latest_checkpoint_path = output_dir / "checkpoint_latest.pt"
    loss_plot_path = output_dir / "loss.svg"
    batch_metrics_path = output_dir / "batch_metrics.jsonl"
    batch_loss_plot_path = output_dir / "batch_loss.svg"
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    train_sample_count = len(cast(Sized, train_dataset))
    val_sample_count = len(cast(Sized, val_dataset)) if val_dataset is not None else 0
    resume_state: ResumeState | None = None
    if config.resume_from_checkpoint is not None:
        resume_state = load_resume_state(
            config.resume_from_checkpoint,
            model=model,
            model_config=model_config,
            optimizer=optimizer,
            device=device,
            steps_per_epoch=len(train_loader),
            sampler_generator=sampler_generator,
        )
        if resume_state.epoch >= config.epochs:
            raise ValueError(
                "resume checkpoint epoch must be lower than configured epochs"
            )

    initial_latest_checkpoint_path = (
        config.resume_from_checkpoint
        if resume_state is not None and config.resume_from_checkpoint is not None
        else str(latest_checkpoint_path)
    )
    status: dict[str, Any] = {
        "status": "running",
        "started_at": started_at,
        "completed_at": None,
        "config_path": str(config_path),
        "metrics_path": str(output_dir / "metrics.jsonl"),
        "batch_metrics_path": str(batch_metrics_path),
        "checkpoint_path": str(final_checkpoint_path),
        "latest_checkpoint_path": initial_latest_checkpoint_path,
        "latest_epoch_checkpoint_path": (
            config.resume_from_checkpoint if resume_state is not None else None
        ),
        "epoch_checkpoint_pattern": str(output_dir / "checkpoint_epoch_{epoch:03d}.pt"),
        "loss_plot_path": str(loss_plot_path),
        "batch_loss_plot_path": str(batch_loss_plot_path),
        "dataset_manifest_path": config.dataset_manifest_path,
        "train_cache_dir": config.train_cache_dir,
        "val_cache_dir": config.val_cache_dir,
        "seed": config.seed,
        "device": str(device),
        "pin_memory": device.type == "cuda",
        "resume_from_checkpoint": config.resume_from_checkpoint,
        "resumed_from_epoch": resume_state.epoch if resume_state is not None else None,
        "resumed_global_step": resume_state.global_step if resume_state is not None else None,
        "optimizer_restored": (
            resume_state.optimizer_restored if resume_state is not None else None
        ),
        "shuffle_restored": resume_state.shuffle_restored if resume_state is not None else None,
        "lr_scheduler": config.lr_scheduler,
        "warmup_steps": config.warmup_steps,
        "min_learning_rate": config.min_learning_rate,
        "exclude_norm_bias_from_weight_decay": config.exclude_norm_bias_from_weight_decay,
        "train_samples": train_sample_count,
        "val_samples": val_sample_count,
        "last_completed_epoch": resume_state.epoch if resume_state is not None else 0,
    }
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"training on {train_sample_count} samples"
        + (f", validating on {val_sample_count} samples" if val_dataset is not None else "")
    )
    print(f"device={device} epochs={config.epochs} batch_size={config.batch_size}")
    if config.resume_from_checkpoint is not None and resume_state is not None:
        restored_text = (
            "restored optimizer" if resume_state.optimizer_restored else "reset optimizer"
        )
        print(
            f"resuming from epoch {resume_state.epoch} "
            f"global_step={resume_state.global_step} ({restored_text})"
        )
    print(
        f"lr={config.learning_rate:g} scheduler={config.lr_scheduler} "
        f"warmup_steps={config.warmup_steps} min_lr={config.min_learning_rate:g}"
    )

    metrics_path = output_dir / "metrics.jsonl"
    if resume_state is None:
        metrics_path.write_text("", encoding="utf-8")
        batch_metrics_path.write_text("", encoding="utf-8")
    else:
        metrics_path.touch()
        batch_metrics_path.touch()
    run_start = time.perf_counter()
    epoch_metrics = load_epoch_metrics(metrics_path) if resume_state is not None else []
    batch_metrics = load_batch_metrics(batch_metrics_path) if resume_state is not None else []
    global_step = resume_state.global_step if resume_state is not None else 0
    if batch_metrics:
        global_step = max(global_step, batch_metrics[-1].global_step)
    if config.warmup_steps > 0 or config.lr_scheduler != "none":
        set_optimizer_learning_rate(
            optimizer,
            lr_schedule.learning_rate_for_step(max(1, global_step)),
        )

    def record_batch_metrics(metrics: BatchMetrics) -> None:
        batch_metrics.append(metrics)
        write_jsonl(batch_metrics_path, asdict(metrics))
        write_batch_loss_svg(batch_metrics, epoch_metrics, batch_loss_plot_path)

    try:
        start_epoch = resume_state.epoch + 1 if resume_state is not None else 1
        for epoch in range(start_epoch, config.epochs + 1):
            epoch_start = time.perf_counter()
            train_total, train_policy, train_value, global_step = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                config.value_weight,
                epoch=epoch,
                log_every_steps=config.log_every_steps,
                global_step_start=global_step,
                lr_schedule=lr_schedule,
                batch_metrics_callback=record_batch_metrics,
            )
            val_total: float | None = None
            val_policy: float | None = None
            val_value: float | None = None
            if val_loader is not None:
                val_total, val_policy, val_value = evaluate(
                    model,
                    val_loader,
                    device,
                    config.value_weight,
                )

            metrics = EpochMetrics(
                epoch=epoch,
                train_total_loss=train_total,
                train_policy_loss=train_policy,
                train_value_loss=train_value,
                val_total_loss=val_total,
                val_policy_loss=val_policy,
                val_value_loss=val_value,
                elapsed_seconds=time.perf_counter() - epoch_start,
            )
            epoch_metrics.append(metrics)
            write_jsonl(metrics_path, asdict(metrics))

            saved_at = dt.datetime.now(dt.timezone.utc).isoformat()
            epoch_checkpoint_path = output_dir / f"checkpoint_epoch_{epoch:03d}.pt"
            checkpoint = build_checkpoint(
                model,
                model_config,
                optimizer,
                config,
                device,
                epoch=epoch,
                global_step=global_step,
                sampler_generator=sampler_generator,
                metrics=metrics,
                saved_at=saved_at,
                completed_at=None,
            )
            save_checkpoint(epoch_checkpoint_path, checkpoint)
            save_checkpoint(latest_checkpoint_path, checkpoint)
            write_loss_svg(epoch_metrics, loss_plot_path)
            write_batch_loss_svg(batch_metrics, epoch_metrics, batch_loss_plot_path)
            status["last_completed_epoch"] = epoch
            status["latest_checkpoint_path"] = str(latest_checkpoint_path)
            status["latest_epoch_checkpoint_path"] = str(epoch_checkpoint_path)
            status["elapsed_seconds"] = time.perf_counter() - run_start
            status_path.write_text(
                json.dumps(status, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            val_text = (
                f" val_total={val_total:.4f} val_policy={val_policy:.4f} val_value={val_value:.4f}"
                if val_total is not None and val_policy is not None and val_value is not None
                else ""
            )
            print(
                f"epoch {epoch:03d}/{config.epochs:03d} "
                f"train_total={train_total:.4f} "
                f"train_policy={train_policy:.4f} train_value={train_value:.4f}"
                f"{val_text} elapsed={metrics.elapsed_seconds:.1f}s",
                flush=True,
            )

        completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
        final_checkpoint = build_checkpoint(
            model,
            model_config,
            optimizer,
            config,
            device,
            epoch=epoch_metrics[-1].epoch,
            global_step=global_step,
            sampler_generator=sampler_generator,
            metrics=epoch_metrics[-1],
            saved_at=completed_at,
            completed_at=completed_at,
        )
        save_checkpoint(final_checkpoint_path, final_checkpoint)
        save_checkpoint(latest_checkpoint_path, final_checkpoint)
        status["status"] = "completed"
        status["completed_at"] = completed_at
        status["elapsed_seconds"] = time.perf_counter() - run_start
        status_path.write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"saved checkpoint to {final_checkpoint_path}")
        print(f"saved latest checkpoint to {latest_checkpoint_path}")
        print(f"saved loss plot to {loss_plot_path}")
        print(f"saved batch loss plot to {batch_loss_plot_path}")
        return output_dir
    except Exception:
        status["status"] = "failed"
        status["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        status["elapsed_seconds"] = time.perf_counter() - run_start
        status_path.write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the supervised McChess baseline.")
    parser.add_argument("config", type=Path, help="YAML training config.")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        help="Resume weights and optimizer state from a supervised training checkpoint.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_training(
        args.config,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
