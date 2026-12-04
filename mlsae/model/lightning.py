import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import einops
import torch
import wandb
import wandb.plot
from huggingface_hub import PyTorchModelHubMixin
from jaxtyping import Float, Int
from lightning.pytorch import LightningModule
from simple_parsing import Serializable
from torchmetrics import MetricCollection
from tuned_lens import TunedLens

from mlsae.metrics import (
    AuxiliaryLoss,
    DeadLatents,
    LayerwiseFVU,
    LayerwiseL1Norm,
    # LayerwiseLogitKLDiv,
    # LayerwiseLogitMSE,
    LayerwiseLossDelta,
    LayerwiseMSE,
    LayerwiseWrapper,
    MSELoss,
)
from mlsae.model.autoencoders import (
    TopKSAE,
    TopKSAEOut,
    unit_norm_decoder,
    unit_norm_decoder_gradient,
)
from mlsae.model.geom_median import geometric_median
from mlsae.model.transformers import GPT2Transformer, PythiaTransformer
from mlsae.model.transformers.gemma2 import GemmaTransformer
from mlsae.model.transformers.llama import LlamaTransformer
from mlsae.model_card import model_card_template


@dataclass
class MLSAEConfig(Serializable):
    """The autoencoder configuration."""

    dead_tokens_threshold: int = 10_000_000
    """The number of tokens after which a latent is flagged as dead during training."""

    expansion_factor: int = 64
    """The ratio of the number of latents to the number of inputs."""

    k: int = 32
    """The number of largest latents to keep."""

    # TODO: Make this optional and default to a power of 2 close to d_model / 2.
    auxk: int | None = 256
    """The number of dead latents with which to model the reconstruction error."""

    auxk_coef: float | None = 1 / 32
    """The coefficient of the auxiliary loss."""

    dead_threshold: float = 1e-3
    """The threshold activation for a latent to be considered activated."""

    # TODO: Make this optional and default to the scaling law from Gao et al [2024].
    lr: float = 1e-4
    """The learning rate."""

    standardize: bool = True
    """Whether to standardize the inputs."""

    skip_special_tokens: bool = True
    """Whether to ignore special tokens."""

    tuned_lens: bool = False
    """Whether to apply a pretrained tuned lens before the encoder (translator l+1 on
    block l's output, identity on the last block)."""

    dead_count_optimizer_steps: bool = False
    """If True, advance the dead-latent counter once per optimizer step (matching
    `dead_tokens_threshold` = 10M tokens). Defaults to False to keep the released
    per-micro-batch counter (155,648 tokens) for comparability across checkpoints."""


def default_auxk(n_inputs: int) -> int:
    """Nearest power of two to d_model / 2 (Gao et al., 2024)."""
    return 1 << round(math.log2(max(n_inputs // 2, 1)))


def aligned_translator_index(block: int, n_translators: int) -> int | None:
    """Translator index for block `block`'s output (0-based, excluding the embedding):
    translator `block + 1`, or None (identity) for the last block."""
    idx = block + 1
    return idx if idx < n_translators else None


def validate_lens_checkpoint_hparams(
    hparams: Mapping[str, Any], source: str = "checkpoint"
) -> None:
    """Refuse to load a tuned-lens checkpoint or pretrained config lacking `lens_aligned=True`."""
    if hparams.get("tuned_lens") and not hparams.get("lens_aligned"):
        raise ValueError(
            f"Refusing to load misaligned tuned-lens {source}: saved hyperparameters have "
            "`tuned_lens=True` without `lens_aligned=True`. This code only supports aligned "
            "tuned-lens models (translator l+1 on block l, identity on the last block); use "
            "the `camera-ready` tag to inspect pre-fix checkpoints."
        )


def create_untransform_hidden(tuned_lens: TunedLens):
    invs = []
    lens: torch.nn.Linear
    for lens in tuned_lens.layer_translators:  # type: ignore
        w = lens.weight.detach().float()
        invs.append(torch.linalg.inv(w + torch.eye(w.shape[0], device=w.device)))

    def untransform_hidden(h: torch.Tensor, idx: int) -> torch.Tensor:
        lens: torch.nn.Linear = tuned_lens.layer_translators[idx]  # type: ignore
        inv: torch.Tensor = invs[idx]
        if inv.device != h.device:
            inv = inv.to(h.device)
            invs[idx] = inv
        b: torch.Tensor = lens.bias.to(h.device).float()
        # Full matrix inverse x = (I + W)^{-1} (y - b) in true float32 with autocast
        # disabled (under 16-mixed, .float() matmul alone is cast back down to fp16/bf16,
        # and the translators have condition numbers up to ~440).
        with torch.autocast(h.device.type, enabled=False):
            out = (h.float() - b) @ inv.T
        return out.to(h.dtype)

    return untransform_hidden


class MLSAETransformer(
    LightningModule,
    PyTorchModelHubMixin,
    model_card_template=model_card_template(True),
    license="mit",
    language="en",
    library_name="mlsae",
    repo_url="https://github.com/tim-lawson/mlsae",
    tags=["arxiv:2409.04185"],
):
    loss_true: Float[torch.Tensor, "n_layers"]
    loss_pred: Float[torch.Tensor, "n_layers"]
    logits_true: Float[torch.Tensor, "n_layers pos d_vocab"]
    logits_pred: Float[torch.Tensor, "n_layers pos d_vocab"]

    def __init__(
        self,
        model_name: str = "EleutherAI/pythia-70m-deduped",
        layers: list[int] | None = None,
        expansion_factor: int = 16,
        k: int = 32,
        auxk: int | None = 256,
        auxk_coef: float | None = 1 / 32,
        dead_tokens_threshold: int = 10_000_000,
        dead_threshold: float = 1e-3,
        lr: float = 1e-4,
        standardize: bool = True,
        skip_special_tokens: bool = True,
        max_length: int = 2048,
        batch_size: int = 1,
        accumulate_grad_batches: int = 64,
        tuned_lens: bool = False,
        # NOTE: These are only used for loading pretrained models
        dead_steps_threshold: int | None = None,
        dead_count_optimizer_steps: bool = False,
        lens_aligned: bool | None = None,
    ) -> None:
        """
        Multi-Layer Sparse Autoencoder (MLSAE) PyTorch Lightning module.
        Includes the underlying transformer.

        References:

        - [Gao et al., 2024. Scaling and evaluating sparse autoencoders.](https://cdn.openai.com/papers/sparse-autoencoders.pdf)
        - [Bricken et al., 2023. Towards Monosemanticity.](https://transformer-circuits.pub/2023/monosemantic-features)

        Args:
            model_name (str): The name of a pretrained model.

            layers (list[int] | None): The layers to train on.
                If None, all layers are trained on. Defaults to None.

            expansion_factor (int): The ratio of the number of latents to the number of
                inputs. Defaults to 16.

            k (int): The number of largest latents to keep. Defaults to 32.

            auxk (int | None): The number of dead latents with which to model the
                reconstruction error. Defaults to 256.

            auxk_coef (float | None): The coefficient of the auxiliary loss.
                Defaults to 1 / 32.

            dead_tokens_threshold (int): The number of tokens after which a latent is
                flagged as dead during training. Defaults to 10 million.

            dead_threshold (float): The threshold for a latent to be considered
                activated. Defaults to 1e-3.

            lr (float): The learning rate. Defaults to 1e-4.

            standardize (bool): Whether to standardize the inputs. Defaults to True.

            skip_special_tokens (bool): Whether to ignore special tokens.
                Defaults to True.

            max_length (int): The maximum length of a tokenized input sequence.
                Defaults to 2048.

            batch_size (int): The number of sequences in a batch. Defaults to 1.

            accumulate_grad_batches (int): The number of batches over which to
                accumulate gradients. Defaults to 64.
        """

        super().__init__()

        self.model_name = model_name
        self.expansion_factor = expansion_factor
        self.k = k
        self.auxk = auxk
        self.auxk_coef = auxk_coef
        self.dead_tokens_threshold = dead_tokens_threshold
        self.dead_threshold = dead_threshold
        self.lr = lr
        self.standardize = standardize
        self.skip_special_tokens = skip_special_tokens
        self.max_length = max_length
        self.batch_size = batch_size
        self.accumulate_grad_batches = accumulate_grad_batches
        self.tuned_lens = tuned_lens
        self.dead_count_optimizer_steps = dead_count_optimizer_steps
        if self.tuned_lens and lens_aligned is False:
            raise ValueError(
                "Misaligned tuned-lens mode is no longer supported; `lens_aligned` must be True when `tuned_lens=True`."
            )
        self.lens_aligned = bool(lens_aligned) if lens_aligned is not None else False

        # Set the number of steps after which a latent is flagged as dead from the
        # number of tokens per batch and the number of batches per step.
        self.dead_steps_threshold = (
            dead_steps_threshold
            or self.dead_tokens_threshold
            // (self.batch_size * self.max_length * self.accumulate_grad_batches)
        )

        transformer_kwargs = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "skip_special_tokens": self.skip_special_tokens,
            "layers": layers,
            "device": self.device,
        }
        # TODO: Improve this...
        if "pythia" in model_name:
            self.transformer = PythiaTransformer(**transformer_kwargs)
        elif "gpt2" in model_name:
            self.transformer = GPT2Transformer(**transformer_kwargs)
        elif "llama" in model_name:
            self.transformer = LlamaTransformer(**transformer_kwargs)
        elif "gemma" in model_name:
            self.transformer = GemmaTransformer(**transformer_kwargs)
        else:
            raise ValueError(f"Unknown model name: {model_name}")
        self.transformer.eval()
        self.transformer.requires_grad_(False)

        self.layers = self.transformer.layers
        self.n_layers = self.transformer.n_layers
        self.n_inputs = self.transformer.config.hidden_size
        self.n_latents = self.n_inputs * self.expansion_factor

        self.save_hyperparameters(ignore=["autoencoder", "transformer"])

        self.autoencoder: TopKSAE = TopKSAE(
            self.n_inputs,
            self.n_latents,
            self.k,
            self.dead_steps_threshold,
            self.dead_threshold,
            self.auxk,
            self.standardize,
            accumulate_grad_batches=self.accumulate_grad_batches,
            dead_count_optimizer_steps=self.dead_count_optimizer_steps,
        )  # type: ignore

        if self.tuned_lens:
            self.lens = TunedLens.from_model_and_pretrained(
                self.transformer.model,
                self.transformer.model_name,
                map_location=self.device,
            )
            n_blocks = getattr(
                self.transformer.config,
                "num_hidden_layers",
                getattr(self.transformer.config, "n_layer", None),
            )
            if n_blocks is not None and len(self.lens.layer_translators) != n_blocks:
                raise ValueError(
                    f"Expected {n_blocks} tuned-lens translators, got {len(self.lens.layer_translators)}"
                )
            self.lens.eval()
            self.lens.requires_grad_(False)
            self.untransform_hidden = create_untransform_hidden(self.lens)

        self.mse_loss = MSELoss(self.n_layers)
        self.aux_loss = AuxiliaryLoss(self.auxk_coef or 0.0)

        wrap = partial(
            LayerwiseWrapper,
            labels=[f"layer_{layer}" for layer in self.transformer.layers],
        )

        self.train_metrics = MetricCollection(
            {
                "dead/rel": DeadLatents(self.n_latents, self.dead_tokens_threshold),
                "l1": wrap(LayerwiseL1Norm(self.n_layers), prefix="l1/"),
                "mse": wrap(LayerwiseMSE(self.n_layers), prefix="mse/"),
                "fvu": wrap(LayerwiseFVU(self.n_layers), prefix="fvu/"),
            },
            prefix="train/",
        )

        self.val_metrics = MetricCollection(
            {
                "loss/delta": wrap(
                    LayerwiseLossDelta(self.n_layers), prefix="loss/delta/"
                ),
                # "logit/mse": wrap(
                #     LayerwiseLogitMSE(self.n_layers), prefix="logit/mse/"
                # ),
                # "logit/kldiv": wrap(
                #     LayerwiseLogitKLDiv(self.n_layers), prefix="logit/kldiv/"
                # ),
            },
            prefix="val/",
        )

        # logits = (
        #     self.n_layers,
        #     self.transformer.batch_size,
        #     self.transformer.max_length,
        #     self.transformer.config.vocab_size,
        # )
        self.register_buffer("loss_true", torch.zeros(self.n_layers))
        self.register_buffer("loss_pred", torch.zeros(self.n_layers))
        # self.register_buffer("logits_true", torch.zeros(logits))
        # self.register_buffer("logits_pred", torch.zeros(logits))

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: str | None,
        cache_dir: str | Path | None,
        force_download: bool,
        local_files_only: bool,
        token: str | bool | None,
        map_location: str = "cpu",
        strict: bool = False,
        config: dict[str, Any] | None = None,
        **model_kwargs,
    ):
        validate_lens_checkpoint_hparams(
            config if config is not None else model_kwargs,
            source=f"pretrained model {model_id!r}",
        )
        return super()._from_pretrained(
            model_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            map_location=map_location,
            strict=strict,
            **model_kwargs,
        )

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        validate_lens_checkpoint_hparams(
            checkpoint.get(self.CHECKPOINT_HYPER_PARAMS_KEY, {}),
            source="checkpoint",
        )

    def on_train_start(self) -> None:
        if self.tuned_lens:
            self.lens_aligned = True
            self.hparams["lens_aligned"] = True
            if isinstance(getattr(self, "_hub_mixin_config", None), dict):
                self._hub_mixin_config["lens_aligned"] = True

    def train(self, mode: bool = True):
        super().train(mode)
        self.transformer.eval()
        if self.tuned_lens:
            self.lens.eval()
        return self

    def forward(self, tokens: Int[torch.Tensor, "batch pos"]) -> TopKSAEOut:
        inputs = self.forward_lens(self.transformer.forward(tokens))
        topk, recons, auxk, auxk_recons, dead = self.autoencoder.forward(inputs)
        recons = self.inverse_lens(recons)
        return TopKSAEOut(topk, recons, auxk, auxk_recons, dead)

    def _translator_index(self, layer_pos: int) -> int | None:
        return aligned_translator_index(
            int(self.layers[layer_pos]), len(self.lens.layer_translators)  # type: ignore
        )

    def forward_lens(
        self, inputs: Float[torch.Tensor, "layer batch pos n_inputs"]
    ) -> Float[torch.Tensor, "layer batch pos n_inputs"]:
        if not self.tuned_lens:
            return inputs
        self.lens.to(inputs.device)
        out = []
        for layer in range(self.n_layers):
            idx = self._translator_index(layer)
            out.append(
                inputs[layer]
                if idx is None
                else self.lens.transform_hidden(inputs[layer], idx)
            )
        return torch.stack(out)

    def inverse_lens(
        self, recons: Float[torch.Tensor, "layer batch pos n_inputs"]
    ) -> Float[torch.Tensor, "layer batch pos n_inputs"]:
        if not self.tuned_lens:
            return recons
        self.lens.to(recons.device)
        out = []
        for layer in range(self.n_layers):
            idx = self._translator_index(layer)
            out.append(
                recons[layer]
                if idx is None
                else self.untransform_hidden(recons[layer], idx)
            )
        return torch.stack(out)

    def training_step(
        self, batch: dict[str, Int[torch.Tensor, "batch pos"]], batch_idx: int
    ) -> Float[torch.Tensor, ""]:
        inputs = self.forward_lens(self.transformer.forward(batch["input_ids"]))

        if batch_idx == 0 and self.global_step == 0:
            self.autoencoder.pre_encoder_bias.data = geometric_median(inputs)

        topk, recons, auxk, auxk_recons, dead = self.autoencoder.forward(inputs)

        train_metrics = self.train_metrics.forward(
            inputs=inputs,
            indices=topk.indices,
            values=topk.values,
            recons=recons,
        )

        mse_loss = self.mse_loss.forward(inputs=inputs, recons=recons)
        aux_loss = self.aux_loss.forward(
            inputs=inputs, recons=recons, auxk_recons=auxk_recons
        )
        loss = mse_loss + aux_loss

        self.log_dict(
            {
                **train_metrics,
                "loss/total": loss,
                "loss/mse": mse_loss,
                "loss/auxk": aux_loss,
                "train/dead/abs": dead,
            }
        )

        return loss

    def forward_at_layer(
        self,
        inputs: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        recons: Float[torch.Tensor, "n_layers batch pos n_inputs"],
        tokens: Int[torch.Tensor, "batch pos"],
    ) -> None:
        for layer in range(self.n_layers):
            loss = self.transformer.forward_at_layer(
                inputs, layer, return_type="loss", tokens=tokens
            )
            self.loss_true[layer] = loss
            # self.logits_true[layer] = logits

            loss = self.transformer.forward_at_layer(
                recons, layer, return_type="loss", tokens=tokens
            )
            self.loss_pred[layer] = loss
            # self.logits_pred[layer] = logits

    @torch.no_grad()
    def validation_step(self, batch: dict[str, Int[torch.Tensor, "batch pos"]]) -> None:
        # On resume, Lightning reruns one validation batch (the checkpoint is written
        # before the validation loop is marked done). Under the default dead-latent
        # counter every encode ticks `last_nonzero`, so skip that duplicate batch to
        # keep resumed runs bit-identical to uninterrupted ones.
        if self._trainer is not None and self.trainer.fit_loop.epoch_loop.restarting:
            return
        tokens = batch["input_ids"]
        clean = self.transformer.forward(tokens)
        inputs = self.forward_lens(clean)
        topk, recons, auxk, auxk_recons, dead = self.autoencoder.forward(inputs)
        recons = self.inverse_lens(recons)

        self.forward_at_layer(clean, recons, tokens)
        val_metrics = self.val_metrics.forward(
            loss_true=self.loss_true,
            loss_pred=self.loss_pred,
            # logits_true=self.logits_true,
            # logits_pred=self.logits_pred,
        )

        self.log_dict(val_metrics)

    @torch.no_grad()
    def test_step(self, batch: dict[str, Int[torch.Tensor, "batch pos"]]) -> None:
        tokens = batch["input_ids"]
        clean = self.transformer.forward(tokens)
        inputs = self.forward_lens(clean)
        topk, recons_t, auxk, auxk_recons, dead = self.autoencoder.forward(inputs)

        # NOTE: We compute the reconstruction error *before* the inverse lens
        train_metrics = self.train_metrics.forward(
            inputs=inputs,
            indices=topk.indices,
            values=topk.values,
            recons=recons_t,
        )

        recons = self.inverse_lens(recons_t)

        self.forward_at_layer(clean, recons, tokens)
        val_metrics = self.val_metrics.forward(
            loss_true=self.loss_true,
            loss_pred=self.loss_pred,
            # logits_true=self.logits_true,
            # logits_pred=self.logits_pred,
        )

        mse_loss = self.mse_loss.forward(inputs=inputs, recons=recons_t)
        mse_original = self.mse_loss.forward(inputs=clean, recons=recons)
        aux_loss = self.aux_loss.forward(
            inputs=inputs, recons=recons_t, auxk_recons=auxk_recons
        )
        loss = mse_loss + aux_loss

        self.log_dict(
            {
                **train_metrics,
                **val_metrics,
                "loss/total": loss,
                "loss/mse": mse_loss,
                "loss/mse_original": mse_original,
                "loss/auxk": aux_loss,
            }
        )

    def on_after_backward(self) -> None:
        unit_norm_decoder(self.autoencoder.decoder)
        unit_norm_decoder_gradient(self.autoencoder.decoder)

    def configure_optimizers(self):
        return torch.optim.Adam(  # type: ignore
            self.autoencoder.parameters(), lr=self.lr, eps=6.25e-10
        )

    def _log_latent_histograms(
        self, values: Float[torch.Tensor, "layer batch pos k"]
    ) -> None:
        for layer in range(self.n_layers):
            title = f"latent/layer_{layer}"
            table = wandb.Table(
                # Convert 3-d tensor (batch, pos, n_latents) to 2-d array [[x], ...]
                data=values[layer].detach().cpu().numpy().reshape(-1, 1),
                columns=["latent"],
            )
            wandb.log({title: wandb.plot.histogram(table, "latent", title=title)})
