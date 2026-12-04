import os
from dataclasses import dataclass

import einops
import pandas as pd
import torch
from simple_parsing import field, parse
from tqdm import tqdm

from mlsae.model import DataConfig, MLSAETransformer, TopK, get_test_dataloader
from mlsae.model.decoder import scatter_topk
from mlsae.trainer.config import SweepConfig, initialize
from mlsae.utils import get_device


@dataclass
class Config(SweepConfig):
    data: DataConfig = field(default_factory=DataConfig)
    """The data configuration. Remember to set max_tokens to a reasonable value!"""

    seed: int = 42
    """The seed for global random state."""

    filename: str = "variances.csv"
    """The name of the file to save the results to."""


class Metric:
    def __init__(
        self,
        n_layers: int,
        n_tokens: int,
        n_latents: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_layers = n_layers
        self.n_tokens = n_tokens
        self.n_latents = n_latents
        self.layers = torch.arange(self.n_layers, device=device)

        self.exp_var_l_f = []
        self.exp_var_l_tf = []
        self.var_l = []
        self.rel_var_f = []
        self.rel_var_t = []

    def var(self, x: torch.Tensor):
        layers = self.layers.view((self.n_layers, *([1] * (len(x.shape) - 1))))

        ell = (layers * x).sum(dim=0)
        ell_sq = ((layers**2) * x).sum(dim=0)
        return ell_sq - ell**2

    def update(self, latents: torch.Tensor):
        assert latents.shape == (self.n_layers, self.n_tokens, self.n_latents)

        probs = latents / latents.sum(dim=0)
        probs = probs.nan_to_num_(0.0)

        e_var_l_f = self.var(probs.mean(1)).mean()
        e_var_l_tf = self.var(probs).mean()
        var_l = self.var(probs.mean((1, 2)))

        self.exp_var_l_f.append(e_var_l_f)
        self.exp_var_l_tf.append(e_var_l_tf)
        self.var_l.append(var_l)
        self.rel_var_f.append(e_var_l_f / var_l)
        self.rel_var_t.append(e_var_l_tf / e_var_l_f)

    def compute(self) -> dict[str, float]:
        return dict(
            exp_var_l_f=torch.stack(self.exp_var_l_f).mean().item(),
            exp_var_l_tf=torch.stack(self.exp_var_l_tf).mean().item(),
            var_l=torch.stack(self.var_l).mean().item(),
            rel_var_f=torch.stack(self.rel_var_f).mean().item(),
            rel_var_t=torch.stack(self.rel_var_t).mean().item(),
        )


class DefinedVarianceMetric:
    """
    Equation-defined variance ratios pooled over active (token, latent) pairs only:
    - per-latent (uniform over active latents, uniform over tokens where each latent fires);
    - per-active-pair (uniform over all active (token, latent) pairs).
    Unlike `Metric`, inactive (token, latent) entries (zero vectors) are excluded, so the
    ratios are genuine variance ratios invariant to layer-label shifts.
    """

    def __init__(
        self, n_layers: int, n_latents: int, device: torch.device | str = "cpu"
    ) -> None:
        self.n_layers = n_layers
        self.n_latents = n_latents
        self.layers = torch.arange(n_layers, dtype=torch.float64, device=device)
        self.sum_p = torch.zeros((n_layers, n_latents), dtype=torch.float64, device=device)
        self.sum_var = torch.zeros(n_latents, dtype=torch.float64, device=device)
        self.n_tok = torch.zeros(n_latents, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, latents: torch.Tensor) -> None:
        tot = latents.double().sum(dim=0)  # [T, F]
        active = tot > 0
        if not active.any():
            return
        probs = torch.where(active.unsqueeze(0), latents.double() / tot.clamp_min(1e-30).unsqueeze(0), 0.0)
        lf = self.layers.view(self.n_layers, 1, 1)
        mean_l = (probs * lf).sum(dim=0)
        var_tf = ((probs * (lf**2)).sum(dim=0) - mean_l**2).clamp_min(0.0)
        self.sum_p.add_(probs.sum(dim=1))
        self.sum_var.add_(torch.where(active, var_tf, 0.0).sum(dim=0))
        self.n_tok.add_(active.double().sum(dim=0))

    def compute(self) -> dict[str, float]:
        ok = self.n_tok > 0
        if not ok.any():
            return {
                "defined_rel_var_f": float("nan"),
                "defined_rel_var_t": float("nan"),
                "defined_pair_rel_var_f": float("nan"),
                "defined_pair_rel_var_t": float("nan"),
                "n_active_latents": 0,
            }
        lf = self.layers.view(self.n_layers, 1)
        n = self.n_tok[ok]
        p_lf = self.sum_p[:, ok] / n.unsqueeze(0)
        var_f = ((p_lf * (lf**2)).sum(dim=0) - (p_lf * lf).sum(dim=0) ** 2).clamp_min(0.0)
        p_l = p_lf.mean(dim=1, keepdim=True)
        var_l = ((p_l * (lf**2)).sum() - (p_l * lf).sum() ** 2).clamp_min(0.0)
        e_var_f = var_f.mean()
        e_var_tf = (self.sum_var[ok] / n).mean()

        # Active-pair-weighted version
        w = n / n.sum()
        p_l_pair = (p_lf * w.unsqueeze(0)).sum(dim=1, keepdim=True)
        var_l_pair = ((p_l_pair * (lf**2)).sum() - (p_l_pair * lf).sum() ** 2).clamp_min(0.0)
        e_var_f_pair = (var_f * w).sum()
        e_var_tf_pair = self.sum_var[ok].sum() / n.sum()

        return {
            "defined_rel_var_f": (e_var_f / var_l).item() if var_l > 0 else float("nan"),
            "defined_rel_var_t": (e_var_tf / e_var_f).item() if e_var_f > 0 else float("nan"),
            "defined_pair_rel_var_f": (e_var_f_pair / var_l_pair).item() if var_l_pair > 0 else float("nan"),
            "defined_pair_rel_var_t": (e_var_tf_pair / e_var_f_pair).item() if e_var_f_pair > 0 else float("nan"),
            "n_active_latents": int(ok.sum().item()),
        }


@torch.no_grad()
def main(
    repo_id: str,
    data: DataConfig,
    device: torch.device | str = "cpu",
    out: str | os.PathLike[str] = ".out",
) -> dict:
    os.makedirs(out, exist_ok=True)
    model = MLSAETransformer.from_pretrained(repo_id).to(device)
    model.eval()

    dataloader = get_test_dataloader(model.model_name, data.max_length, data.batch_size)

    tokens_per_step = data.batch_size * data.max_length

    metric = Metric(model.n_layers, tokens_per_step, model.n_latents, device)
    defined = DefinedVarianceMetric(model.n_layers, model.n_latents, device)

    steps = 0
    for i, batch in enumerate(tqdm(dataloader, total=data.max_steps)):
        if i >= data.max_steps:
            break
        inputs = model.forward_lens(model.transformer.forward(batch["input_ids"].to(device)))
        topk, auxk, stats, dead = model.autoencoder.encode(inputs)
        topk = TopK(torch.relu(topk.values), topk.indices)

        latents = scatter_topk(topk, model.n_latents)
        latents = einops.rearrange(latents, "l b t f -> l (b t) f")

        metric.update(latents)
        defined.update(latents)
        steps = i + 1

    row = {
        "model_name": model.model_name,
        "n_layers": model.n_layers,
        "n_latents": model.n_latents,
        "expansion_factor": model.expansion_factor,
        "k": model.k,
        "step": steps,
        "tokens": steps * tokens_per_step,
        **metric.compute(),
        **defined.compute(),
    }
    pd.DataFrame({k: [v] for k, v in row.items()}).to_csv(
        os.path.join(out, f"variances_{repo_id.split('/')[-1]}.csv"), index=False
    )
    return row


def sweep(
    config: Config, device: torch.device, out: str | os.PathLike[str] = ".out"
) -> None:
    os.makedirs(out, exist_ok=True)
    initialize(config.seed)
    rows: list[dict] = []
    for repo_id in config.repo_ids(transformer=True, tuned_lens=config.tuned_lens):
        rows.append(main(repo_id, config.data, device=device, out=out))
    pd.DataFrame(rows).to_csv(os.path.join(out, config.filename), index=False)


if __name__ == "__main__":
    sweep(parse(Config), get_device())
