import os
from dataclasses import dataclass

import pandas as pd
import torch
from simple_parsing import parse
from tqdm import tqdm

from mlsae.model import MLSAETransformer
from mlsae.trainer import SweepConfig
from mlsae.utils import get_device, get_repo_id, normalize


@dataclass
class Config(SweepConfig):
    filename: str = "mmcs.csv"
    """The name of the file to save the results to."""


@torch.no_grad()
def max_cosine_similarity(
    W_dec: torch.Tensor,
    max_latents: int = 16384,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Maximum cosine similarity of each decoder column against ALL other columns (i != j)."""
    W_dec = normalize(W_dec.detach())
    _, n_latents = W_dec.shape
    device = W_dec.device
    if n_latents < max_latents:
        cos_sim = torch.mm(W_dec.T, W_dec)
        cos_sim.fill_diagonal_(float("-inf"))
        return cos_sim.max(dim=0).values
    max_cos_sim = torch.full((n_latents,), float("-inf"), device=device, dtype=W_dec.dtype)
    for i in tqdm(range(0, n_latents, chunk_size), total=(n_latents + chunk_size - 1) // chunk_size):
        end = min(i + chunk_size, n_latents)
        chunk_W_dec = W_dec[:, i:end]
        chunk_cos_sim = torch.mm(W_dec.T, chunk_W_dec)
        cols = torch.arange(end - i, device=device)
        chunk_cos_sim[i + cols, cols] = float("-inf")
        max_cos_sim[i:end] = chunk_cos_sim.max(dim=0).values
    return max_cos_sim


@torch.no_grad()
def get_max_cos_sim(
    model_name: str,
    expansion_factor: int,
    k: int,
    tuned_lens: bool,
    max_latents: int = 16384,
    chunk_size: int = 1024,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, int]:
    repo_id = get_repo_id(
        model_name=model_name,
        expansion_factor=expansion_factor,
        k=k,
        tuned_lens=tuned_lens,
        transformer=True,
    )
    mlsae = MLSAETransformer.from_pretrained(repo_id).to(device).autoencoder
    max_cos_sim = max_cosine_similarity(
        mlsae.decoder.weight, max_latents=max_latents, chunk_size=chunk_size
    )
    return max_cos_sim.cpu(), mlsae.n_latents


def main(
    config: Config, device: torch.device, out: str | os.PathLike[str] = ".out"
) -> None:
    os.makedirs(out, exist_ok=True)
    rows: list[dict[str, str | int | float]] = []
    for model_name, expansion_factor, k in config:
        max_cos_sim, n_latents = get_max_cos_sim(
            model_name=model_name,
            expansion_factor=expansion_factor,
            k=k,
            tuned_lens=config.tuned_lens,
            device=device,
        )
        rows.append(
            {
                "model_name": model_name,
                "n_latents": n_latents,
                "expansion_factor": expansion_factor,
                "k": k,
                "tuned_lens": config.tuned_lens,
                "mean": max_cos_sim.mean().item(),
                "var": max_cos_sim.var().item(),
                "std": max_cos_sim.std().item(),
                "sem": max_cos_sim.std().item() / max_cos_sim.size(0) ** 0.5,
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(out, config.filename), index=False)


if __name__ == "__main__":
    main(parse(Config), get_device())
