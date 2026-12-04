import math
import sys
import types

import pytest
import torch

from mlsae.model.autoencoders.topk import TopKSAE


def test_dead_latent_counter_default_and_optimizer_step_modes() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 3, 8)

    # Default mode: matches the released camera-ready counter bit-for-bit (advances in eval too)
    sae_default = TopKSAE(
        n_inputs=8,
        n_latents=16,
        k=2,
        dead_steps_threshold=5,
        auxk=None,
        accumulate_grad_batches=4,
    )
    sae_default.eval()
    for _ in range(3):
        sae_default.encode(x)
    assert int(sae_default.last_nonzero.max().item()) == 3
    sae_default.train()
    for _ in range(2):
        sae_default.encode(x)
    assert int(sae_default.last_nonzero.max().item()) == 5

    # Opt-in optimizer-step mode: advances once per accumulate_grad_batches micro-batches
    sae = TopKSAE(
        n_inputs=8,
        n_latents=16,
        k=2,
        dead_steps_threshold=5,
        auxk=None,
        accumulate_grad_batches=4,
        dead_count_optimizer_steps=True,
    )
    sae.eval()
    for _ in range(10):
        sae.encode(x)
    assert int(sae.last_nonzero.max().item()) == 0

    sae.train()
    for _ in range(3):
        sae.encode(x)
    assert int(sae.last_nonzero.max().item()) == 0
    sae.encode(x)
    assert int(sae.last_nonzero.max().item()) == 1


def test_mmcs_all_other_latents_full_and_chunked_match() -> None:
    torch.manual_seed(1)
    # Import max_cosine_similarity without requiring lightning/wandb if absent
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[4]
    # Load normalize + max_cosine_similarity directly via normal import when available
    W = torch.randn(12, 20)
    # Make column 0 nearly identical to column 19 (missed if only i < j is checked!)
    W[:, 0] = W[:, 19] + 1e-4 * torch.randn(12)
    W_norm = W / W.norm(dim=0, keepdim=True).clamp_min(1e-8)

    try:
        from figures.mmcs import max_cosine_similarity
    except ModuleNotFoundError:
        pytest.skip("optional dependencies for figures.mmcs not installed")

    full = max_cosine_similarity(W_norm, max_latents=100, chunk_size=7)
    chunked = max_cosine_similarity(W_norm, max_latents=5, chunk_size=7)
    assert torch.allclose(full, chunked, atol=1e-6)
    assert full[0].item() > 0.999 and full[19].item() > 0.999


def test_dists_entropies_zero_log_zero_is_zero() -> None:
    try:
        from mlsae.analysis.dists import Dists
    except ModuleNotFoundError:
        pytest.skip("optional dependencies for mlsae.analysis.dists not installed")

    # Latent 0: fires at layer 0 only -> entropy 0 (not NaN!)
    # Latent 1: fires equally at layers 0 and 1 -> entropy ln(2)
    # Latent 2: never fires -> NaN
    counts = torch.tensor([[10.0, 5.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]])
    totals = counts.clone()
    d = Dists.from_tensors({"counts": counts, "totals": totals}, device="cpu")
    ent = d.entropies
    assert ent[0].item() == pytest.approx(0.0, abs=1e-6)
    assert ent[1].item() == pytest.approx(math.log(2.0), abs=1e-5)
    assert torch.isnan(ent[2]).item()


def test_defined_variance_metric_shift_invariant() -> None:
    try:
        from mlsae.analysis.variances import DefinedVarianceMetric
    except ModuleNotFoundError:
        pytest.skip("optional dependencies for mlsae.analysis.variances not installed")

    torch.manual_seed(2)
    latents = torch.relu(torch.randn(4, 30, 8) - 0.5)
    m = DefinedVarianceMetric(4, 8)
    m.update(latents)
    out = m.compute()
    assert 0.0 <= out["defined_rel_var_t"] <= 1.0
    assert 0.0 <= out["defined_rel_var_f"] <= 1.0
    assert 0.0 <= out["defined_pair_rel_var_t"] <= 1.0
    # Shift layer labels by +10: defined ratios must be identical
    m2 = DefinedVarianceMetric(4, 8)
    m2.layers = m2.layers + 10.0
    m2.update(latents)
    out2 = m2.compute()
    for k in ("defined_rel_var_f", "defined_rel_var_t", "defined_pair_rel_var_f", "defined_pair_rel_var_t"):
        assert out2[k] == pytest.approx(out[k], rel=1e-6)


def test_dataset_centred_fvu_and_tuned_lens_helpers() -> None:
    try:
        from mlsae.metrics.layerwise_fvu import DatasetCentredLayerwiseFVU, LayerwiseFVU
    except ModuleNotFoundError:
        pytest.skip("torchmetrics not installed")

    torch.manual_seed(3)
    x = torch.randn(2, 1, 64, 8) + torch.linspace(-20, 20, 8)
    mu = x.mean(dim=(1, 2), keepdim=True).expand_as(x)
    dc = DatasetCentredLayerwiseFVU(2, 8)
    dc.update(x, mu)
    assert torch.allclose(dc.compute(), torch.ones(2), atol=1e-5)
    rel = LayerwiseFVU(2)
    rel.update(x, mu)
    assert (rel.compute() < 0.05).all()


def test_tuned_lens_inverse_and_alignment() -> None:
    try:
        from mlsae.model.lightning import aligned_translator_index, create_untransform_hidden, default_auxk
    except ModuleNotFoundError:
        pytest.skip("lightning/tuned_lens not installed")

    assert [aligned_translator_index(b, 6) for b in range(6)] == [1, 2, 3, 4, 5, None]
    assert default_auxk(512) == 256 and default_auxk(1024) == 512 and default_auxk(2048) == 1024

    torch.manual_seed(4)
    d = 8
    lin = torch.nn.Linear(d, d)
    torch.nn.init.normal_(lin.weight, std=0.2)
    lens = types.SimpleNamespace(layer_translators=[lin])
    untransform = create_untransform_hidden(lens)  # type: ignore
    h = torch.randn(2, 5, d)
    y = h + lin(h)
    assert torch.allclose(untransform(y, 0), h, atol=1e-5)


def test_geometric_median_handles_exact_duplicate_points() -> None:
    from mlsae.model.geom_median import geometric_median

    pts = torch.zeros(2, 1, 8, 4)
    out = geometric_median(pts)
    assert torch.isfinite(out).all() and torch.allclose(out, torch.zeros(4))


def test_layerwise_loss_delta_averages_across_batches() -> None:
    try:
        from mlsae.metrics.layerwise_loss_delta import LayerwiseLossDelta
    except ModuleNotFoundError:
        pytest.skip("torchmetrics not installed")

    m = LayerwiseLossDelta(2)
    m.update(torch.tensor([1.0, 2.0]), torch.tensor([1.5, 3.0]))
    m.update(torch.tensor([1.0, 2.0]), torch.tensor([2.5, 5.0]))
    assert torch.allclose(m.compute(), torch.tensor([1.0, 2.0]))


def test_dists_metric_uses_int64_counts_and_skips_nonpositive() -> None:
    try:
        from mlsae.analysis.dists import Metric
        from mlsae.model.types import TopK
    except ModuleNotFoundError:
        pytest.skip("optional dependencies for mlsae.analysis.dists not installed")

    m = Metric(n_layers=2, n_latents=4, device="cpu")
    assert m.counts.dtype == torch.int64 and m.totals.dtype == torch.float64
    vals = torch.tensor([[[[1.5, -2.0], [0.0, 3.0]]], [[[-1.0, 2.0], [0.5, 0.0]]]])
    inds = torch.tensor([[[[0, 1], [2, 0]]], [[[1, 3], [3, 2]]]])
    m.update(TopK(vals, inds))
    assert m.counts.tolist() == [[2, 0, 0, 0], [0, 0, 0, 2]]
    assert torch.allclose(m.totals, torch.tensor([[4.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.5]], dtype=torch.float64))


def test_logit_metrics_average_and_kl_direction() -> None:
    try:
        from mlsae.metrics.layerwise_logit_kl_div import LayerwiseLogitKLDiv
        from mlsae.metrics.layerwise_logit_mse import LayerwiseLogitMSE
    except ModuleNotFoundError:
        pytest.skip("torchmetrics not installed")

    g = torch.Generator().manual_seed(7)
    lt = torch.randn(2, 2, 4, 8, generator=g)
    lp = torch.randn(2, 2, 4, 8, generator=g)

    kl = LayerwiseLogitKLDiv(2)
    kl.update(lt, lp)
    kl.update(lt, lp)
    p = torch.softmax(lt, dim=-1)
    expected_kl = (p * (torch.log_softmax(lt, dim=-1) - torch.log_softmax(lp, dim=-1))).sum(-1).mean((1, 2))
    assert torch.allclose(kl.compute(), expected_kl, atol=1e-5)

    mse = LayerwiseLogitMSE(2)
    mse.update(lt, lp)
    mse.update(lt, lp)
    expected_mse = (lt - lp).pow(2).mean((1, 2, 3))
    assert torch.allclose(mse.compute(), expected_mse, atol=1e-5)


def test_validate_lens_checkpoint_hparams_refuses_misaligned() -> None:
    try:
        from mlsae.model.lightning import validate_lens_checkpoint_hparams
    except ModuleNotFoundError:
        pytest.skip("optional dependencies for mlsae.model.lightning not installed")

    # Non-lens checkpoints and aligned tuned-lens checkpoints are allowed
    validate_lens_checkpoint_hparams({})
    validate_lens_checkpoint_hparams({"tuned_lens": False})
    validate_lens_checkpoint_hparams({"tuned_lens": True, "lens_aligned": True})

    # Pre-fix misaligned tuned-lens checkpoints (missing or falsy lens_aligned) are refused
    for bad in (
        {"tuned_lens": True},
        {"tuned_lens": True, "lens_aligned": None},
        {"tuned_lens": True, "lens_aligned": False},
    ):
        with pytest.raises(ValueError, match="lens_aligned"):
            validate_lens_checkpoint_hparams(bad)
