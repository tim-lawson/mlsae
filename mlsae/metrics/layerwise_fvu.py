import torch
from jaxtyping import Float
from torchmetrics import Metric


class LayerwiseFVU(Metric):
    """
    Pooled-variance ratio (released definition): MSE divided by `torch.var(inputs, dim=(1, 2, 3))`.

    Note: because the denominator pools variance across all entries (batch, position, and hidden
    dimension) around a single scalar mean, it includes the spread of the layer mean vector across
    dimensions and therefore differs from dataset-centred FVU (Gao et al., 2024; Bricken et al.,
    2023). Use `DatasetCentredLayerwiseFVU` for standard dataset-centred FVU.
    """

    is_differentiable = True
    full_state_update = False

    layer_mse: Float[torch.Tensor, "n_layers"]
    """Layerwise sum of MSEs between the inputs and reconstructions."""

    layer_var: Float[torch.Tensor, "n_layers"]
    """Layerwise sum of variances of the inputs."""

    def __init__(self, n_layers: int) -> None:
        super().__init__()
        self.add_state(
            "layer_mse", torch.zeros(n_layers, dtype=torch.float), dist_reduce_fx="sum"
        )
        self.add_state(
            "layer_var", torch.zeros(n_layers, dtype=torch.float), dist_reduce_fx="sum"
        )

    @torch.no_grad()
    def update(
        self,
        inputs: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        recons: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        **kwargs,
    ) -> None:
        self.layer_mse.add_(torch.mean((recons - inputs).pow(2), dim=(1, 2, 3)))
        self.layer_var.add_(torch.var(inputs, dim=(1, 2, 3)))

    def compute(self) -> Float[torch.Tensor, "n_layers"]:
        return self.layer_mse / self.layer_var


class DatasetCentredLayerwiseFVU(Metric):
    """
    Standard dataset-centred Fraction of Variance Unexplained (FVU):
    sum_{b, p, d} (x_hat - x)^2 / sum_{b, p, d} (x - mu_l)^2,
    where mu_l is the per-dimension dataset mean at layer l (matching Gao et al., 2024).
    """

    is_differentiable = False
    full_state_update = False

    def __init__(self, n_layers: int, n_inputs: int) -> None:
        super().__init__()
        self.add_state(
            "sse", torch.zeros(n_layers, dtype=torch.float64), dist_reduce_fx="sum"
        )
        self.add_state(
            "sum_x",
            torch.zeros((n_layers, n_inputs), dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "sum_x2", torch.zeros(n_layers, dtype=torch.float64), dist_reduce_fx="sum"
        )
        self.add_state("count", torch.zeros(1, dtype=torch.long), dist_reduce_fx="sum")

    @torch.no_grad()
    def update(
        self,
        inputs: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        recons: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        **kwargs,
    ) -> None:
        x = inputs.double()
        r = recons.double()
        self.sse.add_((r - x).pow(2).sum(dim=(1, 2, 3)))
        self.sum_x.add_(x.sum(dim=(1, 2)))
        self.sum_x2.add_(x.pow(2).sum(dim=(1, 2, 3)))
        self.count.add_(x.shape[1] * x.shape[2])

    def compute(self) -> Float[torch.Tensor, "n_layers"]:
        n = self.count.double().clamp_min(1.0)
        mean = self.sum_x / n
        sst = (self.sum_x2 - n * mean.pow(2).sum(dim=-1)).clamp_min(1e-12)
        return (self.sse / sst).float()
