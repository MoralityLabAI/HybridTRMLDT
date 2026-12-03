"""Train-only NumPy controller and adapter for TRMOutput.latents.

A fixed linear recurrence gives a polynomial readout. Nonlinear TRM states give
a learned mixture of intermediate states, with the same coefficient constraint.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_ARRAY_BYTES = 128 * 1024**2


def array(value, ndim):
    if hasattr(value, "detach"):
        import torch
        if not isinstance(value, torch.Tensor) or value.is_complex() or value.numel() > MAX_ARRAY_BYTES // 8:
            raise ValueError("bounded real tensor required")
        # NumPy has no native BF16 dtype. Convert on CPU explicitly while keeping
        # the recurrent model's tensors and gradients untouched.
        value = value.detach().to(device="cpu", dtype=torch.float64).numpy()
    result = np.asarray(value)
    if result.size > MAX_ARRAY_BYTES // 8:
        raise ValueError("float64 array would exceed 128 MiB")
    if result.ndim != ndim or result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ValueError("finite real numeric array with the documented shape required")
    return result.astype(np.float64)


@dataclass(frozen=True)
class Batch:
    features: np.ndarray
    states: np.ndarray
    targets: np.ndarray
    roots: tuple[str, ...]
    split: str

    def __post_init__(self):
        features, states, targets = array(self.features, 2), array(self.states, 3), array(self.targets, 2)
        if features.nbytes + states.nbytes + targets.nbytes > 256 * 1024**2:
            raise ValueError("converted batch would exceed 256 MiB")
        n, loops, dim = states.shape
        if not 1 <= n <= 8192 or not 1 <= loops <= 128 or not 1 <= dim <= 4096:
            raise ValueError("trace exceeds configured size bounds")
        if features.shape[0] != n or targets.shape != (n, dim) or len(self.roots) != n:
            raise ValueError("batch dimensions disagree")
        if features.shape[1] > 128 or self.split not in ("train", "development", "evaluation"):
            raise ValueError("invalid feature count or split")
        if not all(isinstance(x, str) and x for x in self.roots):
            raise ValueError("nonempty source-root identifiers required")
        for name, value in (("features", features), ("states", states), ("targets", targets)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "roots", tuple(self.roots))


def bounded_coefficients(logits, budget):
    logits = array(logits, 2)
    if not np.isfinite(budget) or not 0 < budget <= 64:
        raise ValueError("0 < L1 coefficient budget <= 64 required")
    u = np.tanh(logits)
    smooth_abs = np.sqrt(u * u + 1e-8)
    denominator = 1. + smooth_abs.sum(axis=1, keepdims=True)
    return budget * u / denominator


def combine(latents, coefficients):
    """Accept native TRMOutput.latents (batch, loop, hidden), or a NumPy trace."""
    states, coefficients = array(latents, 3), array(coefficients, 2)
    if coefficients.shape != states.shape[:2]:
        raise ValueError("one coefficient per batch and loop required")
    return np.einsum("nk,nkd->nd", coefficients, states)


@dataclass(frozen=True)
class Controller:
    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    budget: float
    train_roots: tuple[str, ...]
    training_steps: int

    def __post_init__(self):
        weights, mean, scale = array(self.weights, 2), array(self.mean, 1), array(self.scale, 1)
        if weights.shape[0] != mean.size + 1 or mean.shape != scale.shape or np.any(scale <= 0):
            raise ValueError("inconsistent controller dimensions or scales")
        if not 1 <= weights.shape[1] <= 128 or mean.size > 128:
            raise ValueError("controller exceeds configured dimensions")
        bounded_coefficients(np.zeros((1, 1)), self.budget)
        if type(self.training_steps) is not int or not 0 <= self.training_steps <= 2000:
            raise ValueError("invalid fitted training-step count")
        if not self.train_roots or not all(isinstance(root, str) and root for root in self.train_roots):
            raise ValueError("training roots required")
        for name, value in (("weights", weights), ("mean", mean), ("scale", scale)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "train_roots", tuple(self.train_roots))

    def coefficients(self, features):
        features = array(features, 2)
        if features.shape[1] != self.mean.size:
            raise ValueError("controller feature shape mismatch")
        x = np.column_stack(((features - self.mean) / self.scale, np.ones(features.shape[0])))
        return bounded_coefficients(x @ self.weights, self.budget)

    def predict(self, features, latents):
        return combine(latents, self.coefficients(features))


def loss_gradient(weights, x, states, targets, budget):
    logits = x @ weights
    u = np.tanh(logits)
    smooth_abs = np.sqrt(u * u + 1e-8)
    denominator = 1. + smooth_abs.sum(axis=1, keepdims=True)
    coefficients = budget * u / denominator
    error = combine(states, coefficients) - targets
    loss = float(np.mean(error * error))
    da = 2. * np.einsum("nd,nkd->nk", error, states) / error.size
    du = budget * (da / denominator - (da * u).sum(axis=1, keepdims=True)
                   * (u / smooth_abs) / denominator**2)
    gradient = x.T @ (du * (1. - u * u))
    return loss, gradient


def fit(batch: Batch, *, budget=2., steps=400, learning_rate=.04, shuffle_features=False):
    """Only train labels and roots may enter optimizer or feature scaling."""
    if batch.split != "train":
        raise ValueError("fitting requires a train split")
    if type(steps) is not int or not 1 <= steps <= 2000 or not 0 < learning_rate <= 1:
        raise ValueError("bounded training schedule required")
    bounded_coefficients(np.zeros((1, batch.states.shape[1])), budget)
    features = batch.features.copy()
    if shuffle_features:
        features = features[np.random.default_rng(723).permutation(len(features))]
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-12] = 1.
    x = np.column_stack(((features - mean) / scale, np.ones(len(features))))
    weights = np.zeros((x.shape[1], batch.states.shape[1]))
    first, second = np.zeros_like(weights), np.zeros_like(weights)
    history = []
    for step in range(1, steps + 1):
        loss, gradient = loss_gradient(weights, x, batch.states, batch.targets, budget)
        first = .9 * first + .1 * gradient
        second = .999 * second + .001 * gradient**2
        weights -= learning_rate * (first / (1. - .9**step)) / (np.sqrt(second / (1. - .999**step)) + 1e-8)
        history.append(loss)
    for value in (weights, mean, scale):
        value.setflags(write=False)
    return Controller(weights, mean, scale, budget, tuple(sorted(set(batch.roots))), steps), history


def evaluate(model: Controller, batch: Batch):
    if batch.split == "train" or set(model.train_roots) & set(batch.roots):
        raise ValueError("evaluation roots must be separate from the fitted roots")
    coefficients = model.coefficients(batch.features)
    prediction = combine(batch.states, coefficients)
    return {"mse": float(np.mean((prediction - batch.targets)**2)),
            "coefficient_l1_max": float(np.max(np.sum(np.abs(coefficients), axis=1))),
            "per_case_mse": np.mean((prediction - batch.targets)**2, axis=1).tolist()}


def export_batch(path, batch: Batch, *, source: str):
    if not isinstance(source, str) or not source:
        raise ValueError("source/checkpoint provenance required")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"schema_version": 1, "source": source, "split": batch.split}, sort_keys=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, features=batch.features, states=batch.states, targets=batch.targets,
                            roots=np.asarray(batch.roots), metadata=np.asarray(metadata))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_batch(path):
    path = Path(path)
    if path.stat().st_size > 256 * 1024**2:
        raise ValueError("input exceeds 256 MiB")
    with zipfile.ZipFile(path) as archive:
        if sum(member.file_size for member in archive.infolist()) > 256 * 1024**2:
            raise ValueError("expanded input exceeds 256 MiB")
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {"features", "states", "targets", "roots", "metadata"}:
            raise ValueError("unsupported trace archive")
        metadata = json.loads(str(source["metadata"]))
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1 or not isinstance(metadata.get("source"), str) or not metadata["source"]:
            raise ValueError("invalid trace provenance")
        return Batch(source["features"], source["states"], source["targets"],
                     tuple(source["roots"].tolist()), metadata["split"]), metadata


def save_controller(path, model: Controller):
    """Save small readout weights in an exclusive, pickle-free artifact."""
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, weights=model.weights, mean=model.mean, scale=model.scale,
                            metadata=np.asarray(json.dumps({"schema_version": 1, "budget": model.budget,
                               "train_roots": model.train_roots, "training_steps": model.training_steps})))


def load_controller(path):
    path = Path(path)
    if path.stat().st_size > 1024**2:
        raise ValueError("controller archive exceeds 1 MiB")
    with zipfile.ZipFile(path) as archive:
        if sum(member.file_size for member in archive.infolist()) > 1024**2:
            raise ValueError("expanded controller exceeds 1 MiB")
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {"weights", "mean", "scale", "metadata"}:
            raise ValueError("invalid controller members")
        metadata = json.loads(str(source["metadata"]))
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            raise ValueError("unsupported controller schema")
        return Controller(source["weights"], source["mean"], source["scale"], metadata["budget"],
                          tuple(metadata["train_roots"]), metadata["training_steps"])


def readout_trm_output(model: Controller, features, output):
    """Mix the existing TRMProposer.forward result; leaves its task heads to caller."""
    if not hasattr(output, "latents"):
        raise ValueError("expected TRMOutput with explicit latents")
    return model.predict(array(features, 2), output.latents)
