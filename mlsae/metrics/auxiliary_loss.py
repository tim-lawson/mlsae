import torch
from jaxtyping import Float
from torchmetrics import Metric


class AuxiliaryLoss(Metric):
    """
    Auxiliary loss (AuxK) using the top-`k_aux` dead latents.

    Implementation note (differs from Gao et al., 2024):
    - `error = inputs - recons` is NOT detached, so gradients flow through `recons`.
    - `auxk_recons` is decoded with `pre_encoder_bias` in standardised units (without
      undoing per-vector mean/std), whereas `error` is in raw input units.
    - When no latents are dead, `auxk_recons == pre_encoder_bias`, leaving a non-zero term.
    - Normalization divides by the mean per-vector error variance across the batch.
    Kept as implemented here for fidelity to the trained checkpoints.
    """

    is_differentiable = True
    full_state_update = False

    auxk_coef: float
    """Coefficient of the auxiliary loss."""

    auxk_mse: Float[torch.Tensor, ""]
    """Sum of MSEs between reconstruction errors and top-`k_aux` reconstructions."""

    def __init__(self, auxk_coef: float) -> None:
        super().__init__()
        self.auxk_coef = auxk_coef
        self.add_state(
            "auxk_mse",
            torch.zeros(1, dtype=torch.float),
            dist_reduce_fx="sum",
        )

    def update(
        self,
        inputs: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        recons: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        auxk_recons: Float[torch.Tensor, "n_layers batch pos n_inputs"] | None,
        **kwargs,
    ) -> None:
        if auxk_recons is not None:
            error = inputs - recons
            self.auxk_mse.add_(
                (error - auxk_recons).pow(2).mean()
                / (error - torch.mean(error, dim=3, keepdim=True)).pow(2).mean()
            )

    def compute(self) -> Float[torch.Tensor, ""]:
        return self.auxk_coef * self.auxk_mse.nan_to_num(0)
