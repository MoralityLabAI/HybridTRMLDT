"""Native random TRM interface checks; no trained checkpoint or rollout."""
import numpy as np
import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)

from research_gym.isp03.readout import Batch, array, combine, fit, readout_trm_output
from research_gym.neural.trm import TRMOutput, TRMProposer


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_random_trm_latents_and_unchanged_head(dtype):
    torch.set_num_threads(1)
    torch.manual_seed(812)
    proposer = TRMProposer(latent_dim=8, recurrence_steps=4).eval().to(dtype)
    features = torch.randn(6, proposer.feature_dim).to(dtype)
    with torch.no_grad():
        output = proposer(features)
    assert isinstance(output, TRMOutput)
    original_latents = output.latents.detach().clone()
    latents = output.latents.to(dtype)
    # One-hot readout agrees with the exact same native task head, after the
    # explicitly declared dtype roundtrip. The model stays frozen.
    expected_final = latents[:, -1]
    onehot = np.tile(np.eye(4)[-1], (6, 1))
    recovered_final = torch.from_numpy(combine(latents, onehot)).to(dtype)
    with torch.no_grad():
        assert torch.equal(proposer.action_head(recovered_final), output.action_logits)
    context = features[:, :2]
    trace = Batch(context, latents, expected_final,
                  tuple(f"native-interface-{i}" for i in range(6)), "train")
    controller, _ = fit(trace, steps=5)
    adapted_output = TRMOutput(output.action_logits, output.mode_logits,
                              output.conflict_logits, output.provenance_logits, latents)
    mixed = readout_trm_output(controller, context, adapted_output)
    mixed_tensor = torch.from_numpy(mixed).to(output.latents.dtype)
    with torch.no_grad():
        logits = proposer.action_head(mixed_tensor)
    assert logits.shape == output.action_logits.shape
    assert torch.isfinite(logits).all()
    assert np.isfinite(mixed).all()
    assert not trace.states.flags.writeable
    # Conversion did not change the captured source or native result.
    assert torch.equal(output.latents, original_latents)
    assert all(parameter.grad is None for parameter in proposer.parameters())


def test_tensor_conversion_rejects_complex_values():
    with pytest.raises(ValueError, match="real tensor"):
        array(torch.ones(2, 3, dtype=torch.complex64), 2)


def test_bf16_conversion_preserves_all_represented_values():
    values = torch.tensor([[.1, 3.25, -7., 0]], dtype=torch.bfloat16)
    assert np.array_equal(array(values, 2), values.float().numpy().astype(np.float64))
