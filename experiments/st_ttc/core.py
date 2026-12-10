"""Spectral correction and causally delayed online updates for ST-TTC.

This module only depends on PyTorch. Inputs and labels use the same scale; the
BasicTS integration is responsible for scaling and for computing final metrics.
"""

from collections import deque
import math
from typing import Callable, Deque, Tuple

import torch
from torch import Tensor, nn


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


class SpectralCorrection(nn.Module):
    """Learn grouped amplitude and phase corrections along forecast time.

    Args:
        horizon: Number of predicted time steps, H.
        num_nodes: Number of nodes, N.
        num_channels: Number of forecast channels, C.
        groups: Number of contiguous frequency groups, G. If M = H // 2 + 1
            is not divisible by G, all remaining bins belong to the last group,
            matching the original ST-TTC grouping.

    ``forward`` accepts and returns [B, H, N, C]. Both parameter tensors have
    shape [G, N, C] and start at zero, so the initial operation is an identity
    up to FFT rounding. Frequencies are corrected using complex multiplication
    directly, avoiding an angle operation at zero-valued frequencies.
    """

    def __init__(self, horizon: int, num_nodes: int, num_channels: int = 1,
                 groups: int = 4) -> None:
        super().__init__()
        self.horizon = _positive_integer("horizon", horizon)
        self.num_nodes = _positive_integer("num_nodes", num_nodes)
        self.num_channels = _positive_integer("num_channels", num_channels)
        self.groups = _positive_integer("groups", groups)
        self.freq_bins = self.horizon // 2 + 1
        if self.groups > self.freq_bins:
            raise ValueError(
                f"groups ({self.groups}) must not exceed the number of real "
                f"FFT bins ({self.freq_bins}) for horizon={self.horizon}"
            )
        shape = (self.groups, self.num_nodes, self.num_channels)
        self.lambda_amp = nn.Parameter(torch.zeros(shape))
        self.lambda_phi = nn.Parameter(torch.zeros(shape))
        group_index = torch.arange(self.freq_bins) // (self.freq_bins // self.groups)
        self.register_buffer(
            "group_index", group_index.clamp(max=self.groups - 1), persistent=False
        )

    def _validate_input(self, value: Tensor, name: str = "prediction",
                        single_sample: bool = False) -> None:
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        expected = (self.horizon, self.num_nodes, self.num_channels)
        if (value.ndim != 4 or tuple(value.shape[1:]) != expected
                or value.shape[0] < 1 or (single_sample and value.shape[0] != 1)):
            batch = "1" if single_sample else "B>0"
            raise ValueError(
                f"{name} must have shape [{batch}, {self.horizon}, "
                f"{self.num_nodes}, {self.num_channels}], got {tuple(value.shape)}"
            )
        if not value.is_floating_point():
            raise TypeError(f"{name} must have a real floating-point dtype, got {value.dtype}")

    def forward(self, prediction: Tensor) -> Tensor:
        self._validate_input(prediction)
        if prediction.device != self.lambda_amp.device:
            raise ValueError(
                f"prediction is on {prediction.device}, but the corrector is on "
                f"{self.lambda_amp.device}; move both to the same device"
            )
        spectrum = torch.fft.rfft(prediction, dim=1)
        amplitude = self.lambda_amp[self.group_index].unsqueeze(0)
        phase = self.lambda_phi[self.group_index].unsqueeze(0)
        phase_rotation = torch.complex(torch.cos(phase), torch.sin(phase))
        corrected = spectrum * (1.0 + amplitude) * phase_rotation
        return torch.fft.irfft(corrected, n=self.horizon, dim=1)


class DelayedOnlineAdapter:
    """Update only after every label in a previously issued horizon is known.

    Each call to ``step`` represents one chronologically ordered forecast
    origin. Origin time is ``samples_seen * sample_stride`` in raw time steps;
    its horizon covers times ``origin + 1`` through ``origin + H``. Therefore
    a cached sample becomes available at ``origin + H``, independently of the
    evaluation batch size. Calls must not skip or reorder origins without
    specifying the matching constant ``sample_stride``.

    All mature cached samples receive one Adam update each BEFORE the current
    forecast is corrected. The current target is then cached on CPU solely for
    a future call. The returned forecast is a detached clone and cannot change
    after later updates. Cached base predictions and targets are also detached
    CPU clones, so no base-model graphs or live input buffers are retained.

    ``loss_fn`` receives corrected and target tensors in the input scale
    (normally BasicTS's normalized scale) and must return a finite scalar loss.
    Adaptation explicitly enables gradients, including under outer no_grad.
    There is deliberately no flush operation: labels that have not matured at
    the final forecast origin must not be used for evaluation-time adaptation.
    """

    def __init__(self, corrector: SpectralCorrection,
                 loss_fn: Callable[[Tensor, Tensor], Tensor],
                 learning_rate: float = 1e-4, sample_stride: int = 1) -> None:
        if not isinstance(corrector, SpectralCorrection):
            raise TypeError("corrector must be a SpectralCorrection instance")
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        if (isinstance(learning_rate, bool)
                or not isinstance(learning_rate, (int, float))
                or not math.isfinite(learning_rate) or learning_rate <= 0):
            raise ValueError("learning_rate must be finite and positive")
        self.corrector = corrector
        self.loss_fn = loss_fn
        self.sample_stride = _positive_integer("sample_stride", sample_stride)
        self.optimizer = torch.optim.Adam(corrector.parameters(), lr=learning_rate)
        self.samples_seen = 0
        self.updates = 0
        self._pending: Deque[Tuple[int, Tensor, Tensor]] = deque()

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _update(self, prediction: Tensor, target: Tensor) -> None:
        device = self.corrector.lambda_amp.device
        with torch.enable_grad():
            prediction = prediction.to(device=device)
            target = target.to(device=device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss_fn(self.corrector(prediction), target)
            if not isinstance(loss, Tensor) or loss.numel() != 1:
                raise ValueError("loss_fn must return a scalar torch.Tensor")
            if not bool(torch.isfinite(loss).all()):
                raise ValueError("loss_fn returned a non-finite adaptation loss")
            if not loss.requires_grad:
                raise ValueError("loss_fn must retain gradients through the corrected prediction")
            loss.backward()
            self.optimizer.step()
        self.updates += 1

    def step(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Correct a single [1, H, N, C] forecast, then cache its future labels."""
        self.corrector._validate_input(prediction, "prediction", single_sample=True)
        self.corrector._validate_input(target, "target", single_sample=True)
        if prediction.device != self.corrector.lambda_amp.device:
            raise ValueError("prediction and corrector must be on the same device")
        current_time = self.samples_seen * self.sample_stride
        while self._pending and self._pending[0][0] <= current_time:
            _, old_prediction, old_target = self._pending[0]
            self._update(old_prediction, old_target)
            self._pending.popleft()
        with torch.no_grad():
            result = self.corrector(prediction.detach()).detach().clone()
        self._pending.append((
            current_time + self.corrector.horizon,
            prediction.detach().to(device="cpu").clone(),
            target.detach().to(device="cpu").clone(),
        ))
        self.samples_seen += 1
        return result
