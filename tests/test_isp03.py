from types import SimpleNamespace

import numpy as np
import pytest

from research_gym.isp03.readout import (
    Batch,
    bounded_coefficients,
    combine,
    evaluate,
    export_batch,
    fit,
    load_batch,
    load_controller,
    loss_gradient,
    readout_trm_output,
    save_controller,
)
from research_gym.isp03.run import synthetic


def test_analytic_gradient_matches_finite_difference():
    rng = np.random.default_rng(9)
    x, states, targets = rng.normal(size=(5, 3)), rng.normal(size=(5, 4, 2)), rng.normal(size=(5, 2))
    weights = rng.normal(size=(3, 4)) * .2
    _, gradient = loss_gradient(weights, x, states, targets, 2.)
    for ij in np.ndindex(weights.shape):
        plus, minus = weights.copy(), weights.copy()
        plus[ij] += 1e-6
        minus[ij] -= 1e-6
        estimate = (loss_gradient(plus, x, states, targets, 2.)[0] - loss_gradient(minus, x, states, targets, 2.)[0]) / 2e-6
        assert abs(gradient[ij] - estimate) < 1e-8


def test_signed_coefficients_obey_l1_budget():
    coefficients = bounded_coefficients(np.array([[1e5, -1e5, 0], [-3, 4, -2.]]), 1.5)
    assert (np.abs(coefficients).sum(axis=1) <= 1.5).all()
    assert coefficients[0, 1] < 0 < coefficients[0, 0]


def test_training_improves_bounded_heldout_synthetic_readout():
    train = synthetic((11, 12), split="train")
    test = synthetic((21, 22), split="evaluation")
    model, history = fit(train, steps=200)
    score = evaluate(model, test)
    assert history[-1] < history[0] * .02
    assert score["mse"] < .001
    assert score["coefficient_l1_max"] <= 2
    assert np.allclose(model.mean, train.features.mean(axis=0))
    assert set(model.train_roots).isdisjoint(test.roots)


def test_evaluation_never_trains_or_overlaps_roots():
    train = synthetic((11,), split="train")
    model, _ = fit(train, steps=1)
    with pytest.raises(ValueError):
        fit(synthetic((22,), split="evaluation"))
    with pytest.raises(ValueError):
        evaluate(model, synthetic((11,), split="evaluation"))
    with pytest.raises(ValueError):
        evaluate(model, train)


def test_polynomial_identity_for_linear_recurrence():
    matrix = np.array([[.5, -.7], [.7, .5]])
    vector = np.array([1., 2.])
    states = np.stack([vector, matrix @ vector, matrix @ matrix @ vector])[None]
    coefficients = np.array([[.4, -.6, .3]])
    expected = (.4 * np.eye(2) - .6 * matrix + .3 * matrix @ matrix) @ vector
    assert np.allclose(combine(states, coefficients)[0], expected)


def test_existing_trm_output_interface():
    train = synthetic((11,), split="train")
    model, _ = fit(train, steps=2)
    output = SimpleNamespace(latents=train.states)
    result = readout_trm_output(model, train.features, output)
    assert np.array_equal(result, model.predict(train.features, train.states))
    with pytest.raises(ValueError):
        readout_trm_output(model, train.features, object())


def test_archive_roundtrip_exclusive_write(tmp_path):
    batch = synthetic((11,), split="train")
    path = tmp_path / "trace.npz"
    assert len(export_batch(path, batch, source="unit fixture")) == 64
    loaded, metadata = load_batch(path)
    assert metadata["split"] == "train"
    assert loaded.roots == batch.roots
    assert np.array_equal(loaded.states, batch.states)
    with pytest.raises(FileExistsError):
        export_batch(path, batch, source="unit fixture")


def test_readonly_trace_data_and_invalid_shapes():
    batch = synthetic((11,), split="train")
    with pytest.raises(ValueError):
        batch.states[0, 0, 0] = 1
    with pytest.raises(ValueError):
        Batch(batch.features, batch.states, batch.targets[:1], batch.roots, "train")
    with pytest.raises(ValueError):
        bounded_coefficients(np.zeros((2, 3)), -1)


def test_gradient_at_zero_is_finite():
    batch = synthetic((11,), split="train")
    x = np.column_stack((batch.features, np.ones(len(batch.roots))))
    _, grad = loss_gradient(np.zeros((3, 4)), x, batch.states, batch.targets, 2)
    assert np.isfinite(grad).all()


def test_controller_reload_preserves_predictions(tmp_path):
    train = synthetic((11,), split="train")
    model, _ = fit(train, steps=10)
    path = tmp_path / "controller.npz"
    save_controller(path, model)
    loaded = load_controller(path)
    assert np.array_equal(loaded.predict(train.features, train.states), model.predict(train.features, train.states))
    assert loaded.train_roots == model.train_roots
