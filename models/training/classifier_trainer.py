"""Classification training loop for ResNet / EfficientNet."""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.architectures.efficientnet import EfficientNetModel
from models.architectures.resnet import ResNetModel
from models.data.dataloaders import build_dataloaders
from models.data.mixing import dominant_labels, mix_batch, mixing_enabled
from models.training.config import ClassifyTrainConfig


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and Torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str) -> torch.device:
    """Resolve ``auto`` / ``cpu`` / ``cuda`` device strings."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_classifier(
    config: ClassifyTrainConfig, num_classes: int, device: torch.device
) -> ResNetModel | EfficientNetModel:
    """Construct a ResNet or EfficientNet from config."""
    common = {
        "variant": config.model.variant,
        "num_classes": num_classes,
        "pretrained": config.model.pretrained,
        "weights_path": config.model.weights_path,
        "device": device,
        "freeze_backbone": config.model.freeze.backbone,
        "freeze_except_last_n": config.model.freeze.except_last_n,
    }
    arch = config.model.architecture
    if arch == "resnet":
        model = ResNetModel(**common)
    elif arch == "efficientnet":
        model = EfficientNetModel(**common)
    else:
        raise ValueError(f"Not a classifier architecture: {arch}")

    if config.model.freeze.unfreeze_modules:
        model.unfreeze_modules(config.model.freeze.unfreeze_modules)
    return model


def build_optimizer(model: nn.Module, config: ClassifyTrainConfig) -> Optimizer:
    """Create optimizer over trainable parameters only."""
    params = list(model.trainable_parameters())
    if not params:
        raise RuntimeError("No trainable parameters — check freeze settings")
    opt = config.train.optimizer
    if opt.name == "adamw":
        return AdamW(params, lr=opt.lr, weight_decay=opt.weight_decay)
    if opt.name == "sgd":
        return SGD(
            params,
            lr=opt.lr,
            momentum=opt.momentum,
            weight_decay=opt.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {opt.name}")


def uses_step_interval(config: ClassifyTrainConfig) -> bool:
    """Return whether the scheduler advances after every optimizer step.

    Args:
        config: Parsed classification training config.

    Returns:
        ``True`` for per-step cosine or step schedules. Plateau and ``none``
        stay epoch-level (or unused).
    """
    sched = config.train.scheduler
    if sched.name in {"none", "null", "", "plateau"}:
        return False
    return sched.interval == "step"


def resolve_warmup_iters(config: ClassifyTrainConfig, *, steps_per_epoch: int) -> int:
    """Convert warmup config into scheduler iterations.

    Per-step schedules convert fractional ``warmup_epochs`` with
    ``len(train_loader)``. Epoch schedules keep warmup in whole epochs.

    Args:
        config: Parsed classification training config.
        steps_per_epoch: Number of optimizer steps in one epoch.

    Returns:
        Warmup length in the scheduler's interval units.

    Raises:
        ValueError: If the resolved warmup consumes the whole run.
    """
    sched = config.train.scheduler
    if uses_step_interval(config):
        if steps_per_epoch <= 0:
            raise ValueError("per-step scheduler requires steps_per_epoch > 0")
        if sched.warmup_steps is not None:
            warmup = sched.warmup_steps
        else:
            warmup = int(round(float(sched.warmup_epochs) * steps_per_epoch))
        total = steps_per_epoch * config.train.epochs
        if sched.name == "cosine" and warmup >= total:
            raise ValueError(
                "scheduler warmup must be shorter than the total training steps"
            )
        return warmup
    if sched.warmup_steps is not None:
        raise ValueError("scheduler.warmup_steps requires scheduler.interval: step")
    warmup = int(sched.warmup_epochs)
    if sched.name == "cosine" and warmup >= config.train.epochs:
        raise ValueError("scheduler.warmup_epochs must be < train.epochs")
    return warmup


def build_scheduler(
    optimizer: Optimizer,
    config: ClassifyTrainConfig,
    *,
    steps_per_epoch: int | None = None,
) -> LRScheduler | None:
    """Create LR scheduler or ``None`` from config.

    Args:
        optimizer: Optimizer whose learning rate is scheduled.
        config: Parsed classification training config.
        steps_per_epoch: Required for per-step cosine so ``T_max`` and warmup
            can be counted in optimizer steps.

    Returns:
        A PyTorch scheduler, or ``None`` when scheduling is disabled.
    """
    sched = config.train.scheduler
    if sched.name in {"none", "null", ""}:
        return None

    if sched.name == "step":
        return StepLR(optimizer, step_size=sched.step_size, gamma=sched.gamma)

    if sched.name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=sched.mode,
            factor=sched.factor,
            patience=sched.patience,
            min_lr=sched.eta_min,
        )

    if sched.name == "cosine":
        step_interval = uses_step_interval(config)
        if step_interval:
            if steps_per_epoch is None or steps_per_epoch <= 0:
                raise ValueError(
                    "per-step cosine schedule requires steps_per_epoch > 0"
                )
            total_iters = steps_per_epoch * config.train.epochs
            warmup_iters = resolve_warmup_iters(config, steps_per_epoch=steps_per_epoch)
        else:
            total_iters = config.train.epochs
            warmup_iters = resolve_warmup_iters(
                config, steps_per_epoch=steps_per_epoch or 1
            )
        cosine_iters = max(total_iters - warmup_iters, 1)
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_iters, eta_min=sched.eta_min)
        if warmup_iters <= 0:
            return cosine
        warmup = LinearLR(
            optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_iters,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_iters],
        )

    raise ValueError(f"Unsupported scheduler: {sched.name}")


def _amp_dtype(dtype_name: str) -> torch.dtype:
    """Map a config AMP dtype name to a ``torch.dtype``."""
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float16


def resolve_amp(
    config: ClassifyTrainConfig, device: torch.device
) -> tuple[bool, torch.dtype, str | None]:
    """Resolve whether autocast runs and which dtype it uses.

    Mixed precision is enabled on CPU and CUDA. ``GradScaler`` is not part of
    this helper; the trainer enables it only for CUDA ``float16``.

    Args:
        config: Parsed classification training config.
        device: Device the training loop will run on.

    Returns:
        ``(amp_effective, amp_dtype, amp_dtype_effective)``. The effective
        dtype name is ``None`` when mixed precision is off.

    Raises:
        ValueError: If ``float16`` mixed precision is requested on CPU.
    """
    mp = config.train.mixed_precision
    amp_dtype = _amp_dtype(mp.dtype)
    if mp.enabled and device.type == "cpu" and mp.dtype == "float16":
        raise ValueError(
            "mixed_precision.dtype float16 is not supported on CPU; "
            "use bfloat16 instead"
        )
    if not mp.enabled:
        return False, amp_dtype, None
    return True, amp_dtype, mp.dtype


def _current_lr(optimizer: Optimizer) -> float:
    """Return the first param-group learning rate."""
    return float(optimizer.param_groups[0]["lr"])


def _maybe_record_lr(
    history: list[dict[str, float | int]],
    *,
    step: int,
    lr: float,
    log_every_n_steps: int,
    total_steps: int,
) -> None:
    """Append an LR sample on the logging cadence and on the last step."""
    if step == 0 or step % log_every_n_steps == 0 or step == total_steps:
        if history and history[-1]["step"] == step:
            history[-1]["lr"] = lr
            return
        history.append({"step": step, "lr": lr})


def step_scheduler(
    scheduler: LRScheduler | None,
    metrics: dict[str, float],
    config: ClassifyTrainConfig,
) -> None:
    """Step epoch-level schedulers, including plateau monitors."""
    if scheduler is None:
        return
    if isinstance(scheduler, ReduceLROnPlateau):
        monitor = config.train.scheduler.monitor
        if monitor not in metrics:
            raise KeyError(
                f"scheduler.monitor '{monitor}' not in metrics {list(metrics)}"
            )
        scheduler.step(metrics[monitor])
        return
    scheduler.step()


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    hard = dominant_labels(targets)
    return (preds == hard).float().mean().item()


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module
) -> dict[str, float]:
    """Run validation and return loss/accuracy."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, targets) * bs
        n += bs
    return {"val_loss": total_loss / max(n, 1), "val_accuracy": total_acc / max(n, 1)}


def train_classifier(config: ClassifyTrainConfig) -> dict:
    """Train a classification model from ``ClassifyTrainConfig``.

    Args:
        config: Parsed classification training config.

    Returns:
        Summary dict with best metrics and artifact paths.
    """
    set_seed(config.experiment.seed, config.experiment.deterministic)
    device = resolve_device(config.experiment.device)
    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "config.yml")

    assert config.data.train_dataset is not None
    assert config.data.val_dataset is not None

    selection = config.data.selection
    train_split = config.data.train_dataset.split
    val_name = config.data.val_dataset.name
    val_root = config.data.val_dataset.root
    val_split = config.data.val_dataset.split
    if selection is not None:
        # Carve both sides from the same train root so holdout cannot drift
        # onto a different catalog row than the stored index hash.
        if train_split.lower() == "train":
            train_split = "train_fit"
        val_name = config.data.train_dataset.name
        val_root = config.data.train_dataset.root
        val_split = "holdout"
    loaders = build_dataloaders(
        train_spec={
            "name": config.data.train_dataset.name,
            "root": config.data.train_dataset.root,
            "split": train_split,
        },
        val_spec={
            "name": val_name,
            "root": val_root,
            "split": val_split,
        },
        batch_size=config.train.batch_size,
        num_workers=config.data.num_workers,
        image_size=config.data.image_size,
        transforms_recipe=config.data.transforms.recipe,
        fraction=selection.fraction if selection is not None else 0.1,
        seed=selection.seed if selection is not None else 42,
        max_samples=config.data.max_samples,
    )
    if loaders.transforms is not None:
        shutil.copy2(
            loaders.transforms.recipe_path,
            output_dir / "transforms_recipe.yml",
        )

    num_classes = config.model.num_classes or loaders.num_classes
    model = build_classifier(config, num_classes=num_classes, device=device)
    # Soft mixed targets use the same CrossEntropyLoss path as hard labels.
    criterion = nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)
    mix_cfg = config.train.mixing
    mix_on = mixing_enabled(mix_cfg)
    mix_generator = torch.Generator()
    mix_generator.manual_seed(int(config.experiment.seed))
    optimizer = build_optimizer(model, config)
    steps_per_epoch = len(loaders.train)
    scheduler = build_scheduler(optimizer, config, steps_per_epoch=steps_per_epoch)
    step_interval = uses_step_interval(config)
    total_steps = steps_per_epoch * config.train.epochs

    use_amp, amp_dtype, amp_dtype_effective = resolve_amp(config, device)
    # GradScaler is for CUDA float16 AMP only; CPU bfloat16 does not need it.
    use_scaler = bool(use_amp and device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    clip_cfg = config.train.grad_clip

    history: list[dict] = []
    early = config.train.early_stopping
    monitor_mode = early.mode if early else "max"
    best_metric = float("inf") if monitor_mode == "min" else float("-inf")
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    patience_left = early.patience if early else None

    print(
        f"Device: {device} | classes: {num_classes} | "
        f"amp={use_amp} dtype={config.train.mixed_precision.dtype} | "
        f"grad_clip={clip_cfg.enabled} max_norm={clip_cfg.max_norm} | "
        f"scheduler={config.train.scheduler.name} "
        f"interval={config.train.scheduler.interval} | "
        f"label_smoothing={config.train.label_smoothing} | "
        f"mixing={'on' if mix_on else 'off'} "
        f"mixup_alpha={mix_cfg.mixup_alpha} cutmix_alpha={mix_cfg.cutmix_alpha} "
        f"prob={mix_cfg.prob} switch_prob={mix_cfg.switch_prob}"
    )
    print(f"Train batches: {len(loaders.train)} | Val batches: {len(loaders.val)}")

    lr_history: list[dict[str, float | int]] = []
    global_step = 0
    _maybe_record_lr(
        lr_history,
        step=0,
        lr=_current_lr(optimizer),
        log_every_n_steps=config.logging.log_every_n_steps,
        total_steps=total_steps,
    )

    run_started = time.perf_counter()
    train_images_total = 0
    train_seconds_total = 0.0

    for epoch in range(1, config.train.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        seen = 0
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()

        pbar = tqdm(loaders.train, desc=f"epoch {epoch}/{config.train.epochs}")
        for step, (images, targets) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if mix_on:
                images, targets = mix_batch(
                    images,
                    targets,
                    config=mix_cfg,
                    num_classes=num_classes,
                    generator=mix_generator,
                )
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                if clip_cfg.enabled:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip_cfg.max_norm
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if clip_cfg.enabled:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), clip_cfg.max_norm
                    )
                optimizer.step()

            global_step += 1
            if step_interval and scheduler is not None:
                scheduler.step()
            lr = _current_lr(optimizer)
            _maybe_record_lr(
                lr_history,
                step=global_step,
                lr=lr,
                log_every_n_steps=config.logging.log_every_n_steps,
                total_steps=total_steps,
            )

            bs = images.size(0)
            running_loss += loss.item() * bs
            running_acc += _accuracy(logits.detach(), targets) * bs
            seen += bs

            if step % config.logging.log_every_n_steps == 0:
                pbar.set_postfix(
                    loss=running_loss / seen,
                    acc=running_acc / seen,
                    lr=lr,
                )

        train_seconds = time.perf_counter() - train_started
        train_loss = running_loss / max(seen, 1)
        train_acc = running_acc / max(seen, 1)
        train_images_per_sec = seen / train_seconds if train_seconds > 0 else 0.0
        train_images_total += seen
        train_seconds_total += train_seconds
        val_metrics = evaluate(model, loaders.val, device, criterion)
        if not step_interval:
            step_scheduler(
                scheduler,
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    **val_metrics,
                },
                config,
            )
            _maybe_record_lr(
                lr_history,
                step=global_step,
                lr=_current_lr(optimizer),
                log_every_n_steps=config.logging.log_every_n_steps,
                total_steps=total_steps,
            )

        epoch_wall_time_s = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            **val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_wall_time_s": epoch_wall_time_s,
            "train_images_per_sec": train_images_per_sec,
        }
        if mix_on:
            row["train_accuracy_approximate"] = True
        history.append(row)
        acc_note = " (approx)" if mix_on else ""
        print(
            f"epoch {epoch}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}{acc_note} "
            f"val_loss={val_metrics['val_loss']:.4f} "
            f"val_acc={val_metrics['val_accuracy']:.4f} "
            f"wall_time={epoch_wall_time_s:.2f}s "
            f"train_images_per_sec={train_images_per_sec:.2f}"
        )

        model.save(
            str(last_path),
            epoch=epoch,
            metrics=row,
            experiment=config.experiment.name,
        )

        monitor = early.monitor if early else "val_accuracy"
        current = row[monitor]
        improved = (
            current < best_metric if monitor_mode == "min" else current > best_metric
        )
        if improved:
            best_metric = current
            model.save(
                str(best_path),
                epoch=epoch,
                metrics=row,
                experiment=config.experiment.name,
                best=True,
            )
            if patience_left is not None and early is not None:
                patience_left = early.patience
        elif patience_left is not None:
            patience_left -= 1
            if patience_left <= 0:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best {monitor}={best_metric:.4f})"
                )
                break

    if lr_history[-1]["step"] != global_step:
        lr_history.append({"step": global_step, "lr": _current_lr(optimizer)})

    wall_time_s = time.perf_counter() - run_started
    train_images_per_sec = (
        train_images_total / train_seconds_total if train_seconds_total > 0 else 0.0
    )
    print(
        f"Training wall time: {wall_time_s:.2f}s | "
        f"train images/sec: {train_images_per_sec:.2f}"
    )

    metrics_path = output_dir / "metrics.json"
    metrics_payload = {
        "amp_effective": use_amp,
        "amp_dtype_effective": amp_dtype_effective,
        "history": history,
        "wall_time_s": wall_time_s,
        "train_images_per_sec": train_images_per_sec,
    }
    if mix_on:
        metrics_payload["train_accuracy_approximate"] = True
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))

    summary = {
        "output_dir": str(output_dir),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_metric": best_metric,
        "history": history,
        "lr_history": lr_history,
        "amp_effective": use_amp,
        "amp_dtype_effective": amp_dtype_effective,
        "wall_time_s": wall_time_s,
        "train_images_per_sec": train_images_per_sec,
    }
    if mix_on:
        summary["train_accuracy_approximate"] = True
    return summary
