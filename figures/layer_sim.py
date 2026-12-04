import os

import torch
from matplotlib import pyplot as plt
from matplotlib.colors import Colormap
from simple_parsing import parse

from mlsae.analysis.dists import Dists
from mlsae.model.autoencoders import TopKSAE
from mlsae.trainer.config import SweepConfig
from mlsae.utils import get_device, normalize


@torch.no_grad()
def get_heatmap_data(
    repo_id: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    mlsae = TopKSAE.from_pretrained(repo_id).to(device)
    W_dec = mlsae.decoder.weight.detach()
    W_dec = normalize(W_dec)

    # Sort latents in descending order of mean layer
    dists = Dists.load(repo_id, device)
    sorted_layer_mean, indices = dists.layer_mean.sort(descending=True)
    W_dec = W_dec[:, indices]

    # Pairwise differences between mean layers (in the same sorted order as W_dec)
    layer_mean = sorted_layer_mean.view(-1, 1) - sorted_layer_mean.view(1, -1)

    # Pairwise cosine similarities between decoder weight vectors
    cos_sim = torch.mm(W_dec.T, W_dec)

    # Remove duplicates and self-similarities
    triu_indices = torch.triu_indices(*cos_sim.shape, offset=1)
    x = layer_mean[*triu_indices].cpu()
    y = cos_sim[*triu_indices].cpu()

    return x, y


def save_heatmap(
    x: torch.Tensor,
    y: torch.Tensor,
    filename: str,
    figsize: tuple[float, float] = (2, 2),
    dpi: int = 300,
    cmap: str | Colormap | None = "magma_r",
) -> None:
    plt.rcParams.update({"axes.linewidth": 0})
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    max_diff = max(float(x.max().item()) if x.numel() > 0 else 5.0, 1.0)
    ax.hist2d(x, y, bins=[64, 512], range=[(0, max_diff), (-0.25, 0.25)], cmap=cmap)
    ax.set_axis_off()
    fig.savefig(filename, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def main(
    config: SweepConfig, device: torch.device, out: str | os.PathLike[str] = ".out"
) -> None:
    os.makedirs(out, exist_ok=True)
    for repo_id in config.repo_ids(transformer=False, tuned_lens=config.tuned_lens):
        filename = f"layer_sim_{repo_id.split('/')[-1]}.pdf"
        x, y = get_heatmap_data(repo_id, device)
        save_heatmap(x, y, os.path.join(out, filename))


if __name__ == "__main__":
    main(parse(SweepConfig), get_device())
