"""Focused numerical and causal tests; run with unittest, without datasets."""

import unittest

import torch
from torch.nn import functional as F

from experiments.st_ttc.core import DelayedOnlineAdapter, SpectralCorrection


def original_amplitude_phase_formula(corrector, prediction):
    """Reference the original ST-TTC grouping and explicit abs/angle formula."""
    spectrum = torch.fft.rfft(prediction, dim=1)
    amplitude, phase = torch.abs(spectrum), torch.angle(spectrum)
    corrected = torch.zeros_like(spectrum)
    group_size = corrector.freq_bins // corrector.groups
    for group in range(corrector.groups):
        start = group * group_size
        end = (corrector.freq_bins if group == corrector.groups - 1
               else (group + 1) * group_size)
        amplitude_offset = corrector.lambda_amp[group][None, None]
        phase_offset = corrector.lambda_phi[group][None, None]
        corrected[:, start:end] = (
            amplitude[:, start:end] * (1 + amplitude_offset)
            * torch.exp(1j * (phase[:, start:end] + phase_offset))
        )
    return torch.fft.irfft(corrected, n=corrector.horizon, dim=1)


class SpectralCorrectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    def test_zero_initialization_is_identity_for_even_and_odd_horizons(self):
        for horizon in (11, 12):
            for channels in (1, 2):
                with self.subTest(horizon=horizon, channels=channels):
                    corrector = SpectralCorrection(horizon, 3, channels)
                    prediction = torch.randn(4, horizon, 3, channels)
                    torch.testing.assert_close(corrector(prediction), prediction)

    def test_matches_original_amplitude_phase_formula(self):
        for horizon in (11, 12):
            for channels in (1, 2):
                with self.subTest(horizon=horizon, channels=channels):
                    corrector = SpectralCorrection(horizon, 3, channels).double()
                    with torch.no_grad():
                        corrector.lambda_amp.normal_(mean=0.1, std=0.4)
                        corrector.lambda_phi.normal_(mean=0.2, std=0.5)
                    prediction = torch.randn(4, horizon, 3, channels, dtype=torch.float64)
                    expected = original_amplitude_phase_formula(corrector, prediction)
                    torch.testing.assert_close(
                        corrector(prediction), expected, rtol=1e-12, atol=1e-12
                    )

    def test_remainder_bins_belong_to_last_group(self):
        corrector = SpectralCorrection(12, 2, groups=4)
        self.assertEqual(corrector.group_index.tolist(), [0, 1, 2, 3, 3, 3, 3])

    def test_gradients_are_finite_including_zero_predictions(self):
        for zero_input in (False, True):
            with self.subTest(zero_input=zero_input):
                corrector = SpectralCorrection(12, 3, 2)
                prediction = (torch.zeros(2, 12, 3, 2) if zero_input
                              else torch.randn(2, 12, 3, 2)).requires_grad_()
                target = torch.randn_like(prediction)
                F.mse_loss(corrector(prediction), target).backward()
                for name, gradient in [
                    ("prediction", prediction.grad),
                    ("amplitude", corrector.lambda_amp.grad),
                    ("phase", corrector.lambda_phi.grad),
                ]:
                    self.assertIsNotNone(gradient, name)
                    self.assertTrue(torch.isfinite(gradient).all().item(), name)


class DelayedOnlineAdapterTests(unittest.TestCase):
    @staticmethod
    def make_adapter(horizon=4, stride=1):
        return DelayedOnlineAdapter(
            SpectralCorrection(horizon, 2, groups=2),
            F.mse_loss,
            learning_rate=0.05,
            sample_stride=stride,
        )

    @staticmethod
    def make_prediction(horizon=4):
        return torch.arange(1, horizon * 2 + 1, dtype=torch.float32).reshape(
            1, horizon, 2, 1
        )

    def test_first_horizon_predictions_do_not_use_any_future_labels(self):
        horizon = 4
        adapter = self.make_adapter(horizon)
        prediction = self.make_prediction(horizon)
        for sample in range(horizon):
            corrected = adapter.step(prediction, prediction + 10)
            torch.testing.assert_close(corrected, prediction)
            self.assertEqual(adapter.updates, 0)
            self.assertEqual(adapter.samples_seen, sample + 1)
            self.assertEqual(adapter.pending_count, sample + 1)
        corrected = adapter.step(prediction, prediction + 10)
        self.assertEqual(adapter.updates, 1)
        self.assertEqual(adapter.samples_seen, horizon + 1)
        self.assertEqual(adapter.pending_count, horizon)
        self.assertGreater((corrected - prediction).abs().max().item(), 1e-4)

    def test_stride_uses_raw_time_steps_for_label_maturity(self):
        horizon, stride = 5, 2
        adapter = self.make_adapter(horizon, stride)
        prediction = self.make_prediction(horizon)
        for sample in range(8):
            adapter.step(prediction, prediction + 10)
            mature = sum(old * stride + horizon <= sample * stride
                         for old in range(sample))
            self.assertEqual(adapter.updates, mature)
            self.assertEqual(adapter.pending_count, sample + 1 - mature)
        self.assertEqual(adapter.updates, 5)

    def test_changing_target_cannot_change_predictions_before_it_matures(self):
        horizon, changed_sample = 4, 2
        adapters = [self.make_adapter(horizon), self.make_adapter(horizon)]
        prediction = self.make_prediction(horizon)
        for sample in range(changed_sample + horizon + 1):
            target_a = prediction + 2
            target_b = prediction - 30 if sample == changed_sample else target_a
            result_a = adapters[0].step(prediction, target_a)
            result_b = adapters[1].step(prediction, target_b)
            if sample < changed_sample + horizon:
                torch.testing.assert_close(result_a, result_b, rtol=0, atol=0)
            else:
                self.assertGreater((result_a - result_b).abs().max().item(), 1e-4)

    def test_batch_chunk_boundaries_do_not_change_online_results(self):
        generator = torch.Generator().manual_seed(19)
        predictions = torch.randn(17, 4, 2, 1, generator=generator) + 2
        targets = predictions * 1.5 + 3

        def evaluate_in_chunks(chunk_size):
            adapter = self.make_adapter()
            results = []
            for start in range(0, len(predictions), chunk_size):
                prediction_batch = predictions[start:start + chunk_size]
                target_batch = targets[start:start + chunk_size]
                for prediction, target in zip(prediction_batch, target_batch):
                    results.append(adapter.step(prediction[None], target[None]))
            return torch.cat(results), adapter

        expected, expected_adapter = evaluate_in_chunks(1)
        for chunk_size in (2, 5, 17):
            with self.subTest(chunk_size=chunk_size):
                actual, adapter = evaluate_in_chunks(chunk_size)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(adapter.updates, expected_adapter.updates)
                self.assertEqual(adapter.pending_count, expected_adapter.pending_count)

    def test_updates_work_under_outer_no_grad_and_outputs_remain_snapshots(self):
        adapter = self.make_adapter()
        prediction = self.make_prediction().requires_grad_()
        target = prediction.detach() + 10
        with torch.no_grad():
            first = adapter.step(prediction, target)
            snapshot = first.clone()
            for _ in range(6):
                last = adapter.step(prediction, target)
        self.assertEqual(adapter.updates, 3)
        self.assertFalse(first.requires_grad)
        self.assertFalse(last.requires_grad)
        self.assertIsNone(prediction.grad)
        torch.testing.assert_close(first, snapshot, rtol=0, atol=0)
        self.assertGreater((last - first).abs().max().item(), 1e-4)

    def test_pending_values_do_not_alias_caller_buffers(self):
        adapters = [self.make_adapter(), self.make_adapter()]
        prediction = self.make_prediction()
        caller_prediction = prediction.clone()
        caller_target = prediction + 10
        adapters[0].step(caller_prediction, caller_target)
        adapters[1].step(prediction, prediction + 10)
        caller_prediction.fill_(999)
        caller_target.fill_(-999)
        for _ in range(4):
            result_a = adapters[0].step(prediction, prediction + 10)
            result_b = adapters[1].step(prediction, prediction + 10)
        torch.testing.assert_close(result_a, result_b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
