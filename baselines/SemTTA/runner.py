"""Causal batch-wise test-time adaptation of forecasting embeddings."""
from collections import deque

import torch
from torch.utils.data import BatchSampler, SequentialSampler
from easytorch.utils import master_only
from basicts.data import TimeSeriesForecastingDataset
from basicts.runners import SimpleTimeSeriesForecastingRunner


class SemDSTNTTTRunner(SimpleTimeSeriesForecastingRunner):
    """Offline training is unchanged; each test gets an isolated adaptation state.

    Only standard contiguous stride-one windows are supported. A batch ending
    at origin s can be used for adaptation at origin s + output_len or later.
    Subclasses can bind the same protocol to another model's embedding names.
    """

    TEMPORAL_PARAMETER_NAMES = ('td_codebook', 'dw_codebook')
    SPATIAL_PARAMETER_NAMES = ('spa_codebook',)
    MODEL_LABEL = 'SemTTA'

    def __init__(self, cfg):
        super().__init__(cfg)
        self.ttt = dict(cfg.get('TEST', {}).get('TTT', {}))

    @classmethod
    def ttt_parameter_names(cls, mode):
        names = {
            'temporal': cls.TEMPORAL_PARAMETER_NAMES,
            'spatial': cls.SPATIAL_PARAMETER_NAMES,
            'joint': cls.TEMPORAL_PARAMETER_NAMES + cls.SPATIAL_PARAMETER_NAMES,
        }
        if mode not in names:
            raise ValueError(f'Unknown TTT MODE {mode!r}; expected temporal, spatial, or joint.')
        return names[mode]

    def _adapt(self, data, parameters, initial, optimizer):
        # eval() disables dropout but allows gradients through frozen layers.
        # Explicitly override the inherited test pipeline's no_grad context.
        with torch.enable_grad():
            optimizer.zero_grad(set_to_none=True)
            result = self.forward(data, train=False)
            loss = self.metric_forward(self.loss, result)
            for name, parameter in parameters.items():
                key = 'SPATIAL_REG' if name in self.SPATIAL_PARAMETER_NAMES else 'TEMPORAL_REG'
                strength = self.ttt.get(key, 0.0)
                if strength:
                    loss = loss + strength * (parameter - initial[name]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {self.MODEL_LABEL} TTT loss.')
            loss.backward()
            clip = self.ttt.get('CLIP_GRAD_PARAM', {'max_norm': 5.0})
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(list(parameters.values()), **clip)
            optimizer.step()

    def _stream(self, loader, parameters, initial, optimizer):
        pending = deque()
        origin = 0
        horizon = loader.dataset.output_len
        self.ttt_updates = 0
        for data in loader:
            size = data['inputs'].shape[0]
            end_origin = origin + size - 1
            # Scaler preprocessing mutates tensors: preserve raw update data.
            raw = {key: value.detach().clone() for key, value in data.items()}
            yield data  # Parent test records predictions BEFORE this update.
            pending.append((end_origin + horizon, raw))
            while pending and pending[0][0] <= end_origin:
                _, mature = pending.popleft()
                self._adapt(mature, parameters, initial, optimizer)
                self.ttt_updates += 1
            origin += size
        # Never flush the queue using labels from beyond the current time.

    @torch.no_grad()
    @master_only
    def test(self, train_epoch=None, save_metrics=False, save_results=False):
        if not self.ttt.get('ENABLED', False):
            return super().test(train_epoch, save_metrics, save_results)
        loader = self.test_data_loader
        if (type(loader.dataset) is not TimeSeriesForecastingDataset
                or type(loader.sampler) is not SequentialSampler
                or type(loader.batch_sampler) is not BatchSampler
                or loader.drop_last
                or not getattr(loader, 'in_order', True)):
            raise ValueError('TTT requires the standard stride-one dataset, sequential '
                             'ordered batches, and DROP_LAST=False.')
        # Evaluation is master-only; avoid DDP collectives during local updates.
        wrapped_model = self.model
        model = wrapped_model.module if isinstance(
            wrapped_model, torch.nn.parallel.DistributedDataParallel) else wrapped_model
        mode = self.ttt.get('MODE', 'joint')
        parameters = {}
        for name in self.ttt_parameter_names(mode):
            parameter = getattr(model, name, None)
            if not isinstance(parameter, torch.nn.Parameter):
                raise ValueError(f'{self.MODEL_LABEL} TTT requires embedding parameter '
                                 f'{name!r}; check the model embedding switches.')
            parameters[name] = parameter
        initial = {name: p.detach().clone() for name, p in parameters.items()}
        flags = [(p, p.requires_grad, p.grad) for p in model.parameters()]
        modes = [(module, module.training) for module in model.modules()]
        selected = {id(p) for p in parameters.values()}
        try:
            self.model = model
            model.eval()
            for p, _, _ in flags:
                p.requires_grad_(id(p) in selected)
                p.grad = None
            groups = []
            for names, lr_key in ((self.TEMPORAL_PARAMETER_NAMES, 'TEMPORAL_LR'),
                                  (self.SPATIAL_PARAMETER_NAMES, 'SPATIAL_LR')):
                group = [parameters[name] for name in names if name in parameters]
                if group:
                    groups.append({'params': group, 'lr': self.ttt.get(lr_key, 1e-4)})
            optimizer = torch.optim.Adam(groups, weight_decay=0.0)
            self.test_data_loader = self._stream(loader, parameters, initial, optimizer)
            result = super().test(train_epoch, save_metrics, save_results)
            self.logger.info('%s TTT (%s): %d embedding updates.',
                             self.MODEL_LABEL, mode, self.ttt_updates)
            return result
        finally:
            # Preserve offline training parameters, gradients and optimizer state,
            # including when evaluation fails. Checkpoints remain offline models.
            for name, p in parameters.items():
                p.copy_(initial[name])
            for p, requires_grad, grad in flags:
                p.requires_grad_(requires_grad)
                p.grad = grad
            for module, training in modes:
                module.training = training
            self.model = wrapped_model
            self.test_data_loader = loader
