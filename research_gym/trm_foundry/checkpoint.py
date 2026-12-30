"""Longitudinal checkpoint atlas manager with immutable SHA-256 manifests and spectral diagnostics.

Full model/optimizer checkpoints are saved to local approved storage outside Git
(e.g., E:\\trm-foundry-01\\checkpoints), while compact immutable JSON manifests,
hashes, spectral statistics, and metrics are written for Git-tracked reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch


def default_checkpoint_steps(total_steps: int) -> list[int]:
    """Geometrically spaced checkpoint schedule preserving all early steps."""
    base = [0, 1, 10, 25, 50, 100, 250, 500, 1000, 2000]
    steps = [s for s in base if s <= total_steps]
    nxt = 4000
    while nxt <= total_steps:
        steps.append(nxt)
        nxt *= 2
    if total_steps not in steps:
        steps.append(total_steps)
    return sorted(set(steps))


def hash_state_dict(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def hash_optimizer_state(opt_state_dict: dict[str, Any]) -> str:
    h = hashlib.sha256()

    def _walk(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu().contiguous()
            h.update(str(tuple(t.shape)).encode("utf-8"))
            h.update(t.numpy().tobytes())
        elif isinstance(obj, dict):
            for k in sorted(obj.keys(), key=lambda x: str(x)):
                h.update(str(k).encode("utf-8"))
                _walk(obj[k])
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        else:
            h.update(repr(obj).encode("utf-8"))

    _walk(opt_state_dict)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def compute_spectral_stats(model: torch.nn.Module, max_matrices: int = 24) -> dict[str, Any]:
    """Compute effective rank, stable rank, and top singular value stats for 2D weight tensors."""
    per_tensor: dict[str, dict[str, float]] = {}
    eff_ranks: list[float] = []
    stable_ranks: list[float] = []
    sigma1s: list[float] = []
    count = 0

    for name, param in model.named_parameters():
        if param.ndim != 2 or min(param.shape) < 8:
            continue
        if count >= max_matrices:
            break
        w = param.detach().to(dtype=torch.float32, device="cpu")
        s = torch.linalg.svdvals(w)
        s_sum = float(s.sum().item())
        s_sq_sum = float((s * s).sum().item())
        sigma1 = float(s[0].item()) if s.numel() > 0 else 0.0
        if s_sum > 1e-12:
            p = (s / s_sum).clamp_min(1e-12)
            entropy = float(-(p * torch.log(p)).sum().item())
            eff_rank = float(math.exp(entropy))
        else:
            eff_rank = 0.0
        stable_rank = float(s_sq_sum / (sigma1 * sigma1 + 1e-12)) if sigma1 > 0 else 0.0
        top4_energy = float((s[:4] * s[:4]).sum().item() / (s_sq_sum + 1e-12))
        per_tensor[name] = {
            "shape": list(param.shape),
            "sigma1": round(sigma1, 5),
            "frobenius_norm": round(math.sqrt(s_sq_sum), 5),
            "effective_rank": round(eff_rank, 3),
            "stable_rank": round(stable_rank, 3),
            "top4_energy_ratio": round(top4_energy, 5),
        }
        eff_ranks.append(eff_rank)
        stable_ranks.append(stable_rank)
        sigma1s.append(sigma1)
        count += 1

    return {
        "summary": {
            "n_matrices": count,
            "mean_effective_rank": round(sum(eff_ranks) / max(len(eff_ranks), 1), 3),
            "mean_stable_rank": round(sum(stable_ranks) / max(len(stable_ranks), 1), 3),
            "mean_sigma1": round(sum(sigma1s) / max(len(sigma1s), 1), 5),
        },
        "per_tensor": per_tensor,
    }


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


class CheckpointManager:
    """Manages local full checkpoints and Git-safe longitudinal manifests."""

    def __init__(
        self,
        run_id: str,
        storage_dir: Path,
        manifest_path: Path,
        *,
        full_checkpoint_steps: set[int] | None = None,
    ) -> None:
        self.run_id = run_id
        self.storage_dir = Path(storage_dir) / run_id
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = Path(manifest_path)
        self.full_checkpoint_steps = full_checkpoint_steps
        self.entries: list[dict[str, Any]] = []
        self._batch_log: list[str] = []

    def record_batch_ids(self, step: int, example_ids: list[str]) -> str:
        digest = hashlib.sha256(",".join(example_ids).encode("utf-8")).hexdigest()[:16]
        self._batch_log.append(f"{step}:{digest}")
        return digest

    def save_checkpoint(
        self,
        *,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        model_spec: dict[str, Any],
        recipe: dict[str, Any],
        init_seed: int,
        dataset_manifest: dict[str, Any],
        train_loss: float,
        lr: float,
        grad_norms: dict[str, float],
        update_norms: dict[str, float],
        dev_metrics: dict[str, Any],
        resource_snapshot: dict[str, Any],
        elapsed_wall_s: float,
        save_full: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        w_sha = hash_state_dict(model.state_dict())
        opt_sha = hash_optimizer_state(optimizer.state_dict())
        spectral = compute_spectral_stats(model)

        should_save = (
            save_full
            if save_full is not None
            else (self.full_checkpoint_steps is None or step in self.full_checkpoint_steps)
        )
        ckpt_path_str: str | None = None
        ckpt_file_sha: str | None = None
        if should_save:
            ckpt_path = self.storage_dir / f"step_{step:06d}.pt"
            payload = {
                "run_id": self.run_id,
                "step": step,
                "init_seed": init_seed,
                "model_spec": model_spec,
                "recipe": recipe,
                "weights_sha256": w_sha,
                "optimizer_sha256": opt_sha,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
            }
            tmp_pt = ckpt_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp_pt)
            os.replace(tmp_pt, ckpt_path)
            ckpt_file_sha = file_sha256(ckpt_path)
            ckpt_path_str = str(ckpt_path)

        batch_chain_sha = hashlib.sha256("\n".join(self._batch_log).encode("utf-8")).hexdigest()
        entry: dict[str, Any] = {
            "run_id": self.run_id,
            "step": int(step),
            "init_seed": int(init_seed),
            "model_name": model_spec.get("name"),
            "arch_family": model_spec.get("arch_family"),
            "weights_sha256": w_sha,
            "optimizer_sha256": opt_sha,
            "full_checkpoint_saved": bool(should_save),
            "checkpoint_local_path": ckpt_path_str,
            "checkpoint_file_sha256": ckpt_file_sha,
            "dataset_sha256": dataset_manifest.get("dataset_sha256"),
            "ordered_minibatch_count": len(self._batch_log),
            "ordered_minibatch_chain_sha256": batch_chain_sha,
            "recent_minibatch_digests": self._batch_log[-8:],
            "train_loss": round(float(train_loss), 6),
            "lr": float(lr),
            "grad_norms_by_tensor": {k: round(float(v), 6) for k, v in grad_norms.items()},
            "update_norms_by_tensor": {k: round(float(v), 6) for k, v in update_norms.items()},
            "spectral_summary": spectral["summary"],
            "spectral_per_tensor": spectral["per_tensor"],
            "dev_metrics": dev_metrics,
            "elapsed_wall_s": round(float(elapsed_wall_s), 3),
            "resource_snapshot": resource_snapshot,
        }
        if extra:
            entry["extra"] = extra

        self.entries.append(entry)
        self.flush_manifest(model_spec=model_spec, recipe=recipe, dataset_manifest=dataset_manifest)
        return entry

    def flush_manifest(
        self,
        *,
        model_spec: dict[str, Any],
        recipe: dict[str, Any],
        dataset_manifest: dict[str, Any],
    ) -> None:
        _atomic_write_json(
            self.manifest_path,
            {
                "schema": "trm_foundry.checkpoint_manifest.v1",
                "run_id": self.run_id,
                "storage_dir": str(self.storage_dir),
                "model_spec": model_spec,
                "recipe": recipe,
                "dataset_manifest": dataset_manifest,
                "checkpoints": self.entries,
            },
        )

    def checkpoint_path(self, step: int) -> Path:
        return self.storage_dir / f"step_{step:06d}.pt"


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload
