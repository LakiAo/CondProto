"""The KRAS training objective and validation selection."""

import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from ...selection import fit_checkpoints
from ..alignment_v1.aligned import routed_model
from .model import parameters
from .protocol import CONDITIONS, SETTINGS, selected_names


@torch.no_grad()
def predict(model, data, panel):
    model.eval()
    specific = []
    for batch in panel.split(128):
        prediction, _, _ = model(data, batch)
        specific.append(prediction.cpu())
    return torch.cat(specific).numpy()


def partition_indices(data, split, job, smoke):
    fold = split["folds"][job["fold"]]
    singles, doubles = selected_names(fold, job["regime"], job["budget"])
    if job.get("draw_seed") is not None:
        rng = random.Random(job["draw_seed"] * 100 + job["fold"])
        doubles = rng.sample(sorted(fold["double_rank"]), len(doubles))
    if smoke:
        singles, doubles = singles[:80], doubles[:80]
    return {
        "train": data.index(singles + doubles),
        "val_single": data.index(fold["val_single"][:40] if smoke else fold["val_single"]),
        "val_double": data.index(fold["val_double"][:40] if smoke else fold["val_double"]),
        "test_single": data.index(split["test"]["single"]),
        "test_double": data.index(split["test"]["double"]),
    }


def condition_scores(truth, prediction, conditions):
    prediction = prediction.astype(np.float64, copy=False)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Invalid KRAS predictions")
    rows = []
    for condition, actual, fitted in zip(conditions, truth.T, prediction.T):
        pearson = None
        if len(actual) > 1 and np.ptp(actual) != 0 and np.ptp(fitted) != 0:
            pearson = float(np.corrcoef(actual, fitted)[0, 1])
        rows.append({
            "condition": condition,
            "n": len(actual),
            "mse": float(np.mean((fitted - actual) ** 2)),
            "pearson": pearson,
        })
    return rows


def _fit_model(data, parts, job, smoke):
    torch.manual_seed(job["seed"])
    model = routed_model(job).to(data.device)
    model.initialize(data, parts["train"])
    initial = model.prototype.vectors.detach().clone() if model.prototype is not None else None
    torch.manual_seed(job["seed"])
    rng = torch.Generator().manual_seed(job["seed"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"],
    )
    columns = list(model.columns)
    targets = data.targets[:, columns]
    dual = job.get("dual", False)
    selectors = ("val_single", "val_double") if dual else ("val_single",)
    val_targets = {name: data.values[parts[name].cpu().numpy()][:, columns] for name in selectors}

    def train_epoch():
        model.train()
        permutation = torch.randperm(len(parts["train"]), generator=rng).to(data.device)
        indices = parts["train"][permutation]
        for batch in indices.split(SETTINGS["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            specific, shared, penalty = model(data, batch, diversity=initial is not None)
            loss = F.mse_loss(specific, targets[batch])
            if shared is not None:
                alpha = SETTINGS["shared_head_weight"]
                loss = (1 - alpha) * loss + alpha * F.mse_loss(shared, targets[batch])
            if penalty is not None:
                loss = loss + SETTINGS["diversity_weight"] * penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), SETTINGS["gradient_clip"], error_if_nonfinite=True,
            )
            optimizer.step()
    def validation_mse(name):
        residual = predict(model, data, parts[name]) - val_targets[name]
        return float(np.square(residual).mean(axis=0).mean())

    tracks, epoch = fit_checkpoints(
        model, train_epoch, validation_mse, selectors,
        1 if smoke else job.get("epochs", SETTINGS["epochs"]), SETTINGS["patience"],
    )
    model.load_state_dict(tracks["val_single"].weights)
    if initial is not None:
        movement = float((model.prototype.vectors.detach() - initial).norm())
        if not math.isfinite(movement) or movement <= 0:
            raise ValueError("KRAS prototype parameters did not receive usable training updates")
    predictions = {"test_single": predict(model, data, parts["test_single"])}
    if dual:
        predictions["test_double_from_single"] = predict(model, data, parts["test_double"])
        model.load_state_dict(tracks["val_double"].weights)
    predictions["test_double"] = predict(model, data, parts["test_double"])
    return predictions, parameters(model), epoch, {key: value.best_epoch for key, value in tracks.items()}


def fit(data, split, job, smoke):
    parts = partition_indices(data, split, job, smoke)
    conditions = CONDITIONS if job["condition"] in ("all", "independent") else (job["condition"],)
    fits = CONDITIONS if job["condition"] == "independent" else (job["condition"],)
    models = [_fit_model(data, parts, dict(job, condition=condition), smoke) for condition in fits]
    selected_epochs = {condition: result[3] for condition, result in zip(fits, models)}
    columns = [CONDITIONS.index(condition) for condition in conditions]
    metrics = []
    for partition in models[0][0]:
        prediction = np.concatenate([result[0][partition] for result in models], axis=1)
        panel = parts["test_double" if partition == "test_double_from_single" else partition]
        truth = data.values[panel.cpu().numpy()][:, columns]
        scores = condition_scores(truth, prediction, conditions)
        if job.get("dual") and len(columns) == len(CONDITIONS):
            true_mean, pred_mean = truth.mean(axis=1, keepdims=True), prediction.mean(axis=1, keepdims=True)
            scores += condition_scores(true_mean, pred_mean, ("partner_mean",))
            scores += condition_scores(
                (truth - true_mean).reshape(-1, 1),
                (prediction - pred_mean).reshape(-1, 1),
                ("partner_centered",),
            )
        metrics.extend(dict(row, partition=partition) for row in scores)
    return {"parameters": models[0][1], "metrics": metrics,
            "epochs": max(result[2] for result in models),
            "best_epoch": models[0][3]["val_single"], "selected_epochs": selected_epochs}
