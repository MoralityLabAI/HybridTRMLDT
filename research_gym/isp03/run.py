"""Fixed-schedule CPU readout experiment over heldout synthetic root draws."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .readout import (
    Batch,
    Controller,
    bounded_coefficients,
    combine,
    evaluate,
    export_batch,
    fit,
    load_batch,
    save_controller,
)


def synthetic(roots, *, split, nonlinear=False):
    states, features, targets, identifiers = [], [], [], []
    transition = np.array([[.5, -.7, .1, 0], [.7, .5, 0, .1], [0, 0, .4, -.6], [0, 0, .6, .4]])
    teacher = np.array([[.7, 0, -.4, .2], [0, .2, .4, 0], [.4, -.6, .2, .1]])
    for root in roots:
        rng = np.random.default_rng(root)
        context = rng.uniform(-1, 1, size=32)
        root_features = np.column_stack((context, context**2))
        current = rng.normal(size=(32, 4))
        sequence = [current]
        for _ in range(3):
            current = current @ transition.T
            if nonlinear:
                current = np.tanh(current)
            sequence.append(current)
        root_states = np.stack(sequence, axis=1)
        coefficients = bounded_coefficients(np.column_stack((root_features, np.ones(32))) @ teacher, 2.)
        states.append(root_states)
        features.append(root_features)
        targets.append(combine(root_states, coefficients))
        identifiers.extend([f"root-{root}"] * 32)
    return Batch(np.concatenate(features), np.concatenate(states), np.concatenate(targets), tuple(identifiers), split)


def experiment(train: Batch, test: Batch, *, output: Path, name: str, steps=400):
    if set(train.roots) & set(test.roots):
        raise ValueError("split root overlap")
    # Fit and select exclusively on training roots before scoring test targets.
    model, history = fit(train, steps=steps)
    static_train = Batch(np.zeros((len(train.roots), 0)), train.states, train.targets, train.roots, "train")
    static, static_history = fit(static_train, steps=steps)
    shuffled, shuffled_history = fit(train, steps=steps, shuffle_features=True)
    depth_losses = np.mean((train.states - train.targets[:, None, :])**2, axis=(0, 2))
    best_depth = int(np.argmin(depth_losses))
    n, loops, _ = test.states.shape
    random_model = Controller(np.random.default_rng(94).normal(size=model.weights.shape), model.mean, model.scale,
                              model.budget, model.train_roots, 0)
    coefficients = {
        "last": np.tile(np.eye(loops)[-1], (n, 1)),
        "mean": np.full((n, loops), 1 / loops),
        "train_best_fixed_depth": np.tile(np.eye(loops)[best_depth], (n, 1)),
        "learned_static": static.coefficients(np.zeros((n, 0))),
        "random_controller": random_model.coefficients(test.features),
        "shuffled_feature_training": shuffled.coefficients(test.features),
        "learned_context_readout": model.coefficients(test.features),
    }
    rows, summaries = [], {}
    for method, weights in coefficients.items():
        per_case = np.mean((combine(test.states, weights) - test.targets)**2, axis=1)
        l1 = np.sum(np.abs(weights), axis=1)
        summaries[method] = {"mse": float(per_case.mean()), "coefficient_l1_max": float(l1.max()),
                             "coefficient_l1_mean": float(l1.mean()), "charged_state_count": loops,
                             "controller_parameters": int(model.weights.size) if "controller" in method or method == "learned_context_readout" or method == "shuffled_feature_training" else (loops if method == "learned_static" else 0)}
        for i, (root, loss) in enumerate(zip(test.roots, per_case)):
            rows.append({"family": name, "root_id": root, "case_id": f"{name}-{i}", "method": method,
                         "mse": float(loss), "coefficient_l1": float(l1[i]), "state_count": loops})
    learned = evaluate(model, test)
    assert abs(learned["mse"] - summaries["learned_context_readout"]["mse"]) < 1e-14
    (output / f"{name}.cases.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    save_controller(output / f"{name}.controller.npz", model)
    return {"family": name, "methods": summaries, "best_fixed_depth_selected_on_train": best_depth,
            "train_roots": sorted(set(train.roots)), "evaluation_roots": sorted(set(test.roots)),
            "n_train_cases": len(train.roots), "n_evaluation_cases": len(test.roots),
            "training_steps_per_fitted_controller": steps, "fitted_controllers": 3,
            "loss_history": {"context": history, "static": static_history, "shuffled": shuffled_history},
            "scope": "public synthetic family, new sampled roots; no model reasoning endpoint"}


def resource_cap():
    if platform.system() != "Linux":
        raise RuntimeError("CLI requires Linux resource limits; call API inside the host hard-cap wrapper")
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))


def run(output: Path, *, train_path=None, test_path=None):
    if (train_path is None) != (test_path is None):
        raise ValueError("both train and evaluation archives required")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    results = []
    if train_path is not None:
        train, train_meta = load_batch(train_path)
        test, test_meta = load_batch(test_path)
        results.append(experiment(train, test, output=output, name="external"))
        sources = {"train": train_meta, "evaluation": test_meta,
                   "train_sha256": hashlib.sha256(Path(train_path).read_bytes()).hexdigest(),
                   "evaluation_sha256": hashlib.sha256(Path(test_path).read_bytes()).hexdigest()}
    else:
        sources = {}
        for nonlinear in (False, True):
            name = "nonlinear_state_mixture" if nonlinear else "linear_polynomial"
            train = synthetic(range(101, 109), split="train", nonlinear=nonlinear)
            test = synthetic(range(201, 205), split="evaluation", nonlinear=nonlinear)
            sources[name] = {
                "train_sha256": export_batch(output / f"{name}.train.npz", train, source="public analytic generator v1"),
                "evaluation_sha256": export_batch(output / f"{name}.evaluation.npz", test, source="public analytic generator v1"),
            }
            results.append(experiment(train, test, output=output, name=name))
    import resource
    summary = {"experiment": "ISP-03", "evidence_class": "synthetic learned-readout diagnostic" if train_path is None else "external trace readout diagnostic",
               "unit": "source-generator root; linear/nonlinear variants share roots",
               "n_units": len(set().union(*(set(row["evaluation_roots"]) for row in results))),
               "n_cases": sum(row["n_evaluation_cases"] for row in results),
               "primary_contrast": "contextual signed mixture versus training-selected fixed and fitted static readouts",
               "physical_dose": "all methods use same stored states; L1 coefficient cap 2",
               "scientific_variation_floor": None, "matched_sham_floor": "random and shuffled-feature controls, descriptive",
               "planned_comparisons": 6 * len(results), "actual_comparisons": 6 * len(results),
               "estimated_resolution_power": "development diagnostic; no population confirmation",
               "readout_selection_exposure": "fixed optimizer and 400 steps; all scaling/depth selection uses training roots",
               "causal_controls": "same state depth, coefficient cap, static fit, random controller, feature shuffle",
               "verdict": "development_only", "coefficient_budget_norm": "l1", "coefficient_budget": 2,
               "trained_checkpoint_evaluations": 0, "llm_rollouts": 0,
               "small_controller_training_updates": sum(row["training_steps_per_fitted_controller"] * row["fitted_controllers"] for row in results),
               "hard_memory_bytes": resource.getrlimit(resource.RLIMIT_AS)[0],
               "hard_cpu_seconds": resource.getrlimit(resource.RLIMIT_CPU)[0],
               "elapsed_seconds": time.monotonic() - started,
               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               "source_file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(Path(__file__).parent.glob("*.py"))},
               "sources": sources, "results": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    resource_cap()
    summary = run(args.output, train_path=args.train, test_path=args.evaluation)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("results", "sources")}, sort_keys=True))


if __name__ == "__main__":
    main()
