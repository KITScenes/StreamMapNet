"""The mmcv-1.x configs of this repository (``data``, ``optimizer``, ``optimizer_config``, ``lr_config``,
``runner``, ``checkpoint_config``, ``log_config``, ``evaluation``) to the fields of mmengine's ``Runner``
(after HRDX's ``adapt_legacy_runner_cfg``). The configs stay as they are; ``tools/train.py`` converts them.

What is kept from mmcv 1.x:

- the train batches come from ``data.shuffler_sampler`` (``InfiniteGroupEachSampleInBatchSampler``: every batch slot
  follows its own sequence, the streaming memory needs consecutive frames) and are collated with the DataContainer
  collate; ``MapDataPreprocessor`` unwraps them as mmcv 1.x's scatter did;
- the optimizer with its ``paramwise_cfg``, gradient clipping and accumulation; the learning rate of ``lr_config``
  (cosine over all iterations down to ``min_lr_ratio`` x lr, the linear warm-up as a factor on it);
- checkpoints and evaluation every ``checkpoint_config.interval`` / ``evaluation.interval`` iterations; the
  evaluation is the dataset's own (``LegacyValHook`` with the inference loop of ``plugin.core.apis.test``);
- ``SyncBN`` (converted only when distributed, as mmengine does), ``find_unused_parameters``, ``dist_params``,
  ``resume_from`` / ``load_from``, and the seed 0 of the old ``tools/train.py``.

Unlike mmcv 1.x (which restarted the sampler) and mmengine (which draws all trained batches again), a resumed run
continues the batch sequence of an uninterrupted one without loading the trained batches
(``ResumableIterBasedTrainLoop``).
"""
from copy import deepcopy

from mmengine.config import Config, ConfigDict

import plugin.core.loops  # noqa: F401  (registers ResumableIterBasedTrainLoop)


def _cd(cfg):
    return ConfigDict(deepcopy(cfg)) if isinstance(cfg, dict) else deepcopy(cfg)


def adapt_legacy_runner_cfg(cfg: Config) -> None:
    """Fill mmengine's runner fields of ``cfg`` in place from its mmcv-1.x fields (no-op if already done)."""
    if cfg.get('train_dataloader', None) is not None:
        return
    data = cfg.get('data', None)
    assert data is not None, 'the config has no `data` section'

    cfg.setdefault('default_scope', 'mmdet3d')
    if 'data_preprocessor' not in cfg.model:
        cfg.model.data_preprocessor = dict(type='MapDataPreprocessor')

    runner = cfg.get('runner', {})
    assert runner.get('type', 'IterBasedRunner') == 'IterBasedRunner', \
        f'only the IterBasedRunner of the configs here is converted, got {runner}'
    max_iters = runner['max_iters']

    samples_per_gpu = data.get('samples_per_gpu', 1)
    workers_per_gpu = data.get('workers_per_gpu', 0)
    shuffler_sampler = _cd(data.get('shuffler_sampler', None))
    assert shuffler_sampler is not None and shuffler_sampler['type'] == 'InfiniteGroupEachSampleInBatchSampler', \
        'training streams sequences: data.shuffler_sampler must be InfiniteGroupEachSampleInBatchSampler'
    cfg.train_dataloader = ConfigDict(
        batch_size=samples_per_gpu,
        num_workers=workers_per_gpu,
        persistent_workers=workers_per_gpu > 0,
        # mmengine always builds a sampler; here it only hands the dataset and the seed to the batch sampler
        sampler=dict(type='DefaultSampler', shuffle=False),
        batch_sampler=shuffler_sampler,
        collate_fn=dict(type='dc_collate', samples_per_gpu=samples_per_gpu),
        dataset=_cd(data.train),
    )
    # resumes without loading the trained batches (plugin/core/loops.py)
    cfg.train_cfg = ConfigDict(type='ResumableIterBasedTrainLoop', max_iters=max_iters)
    # validation and test run outside mmengine's loops: LegacyValHook and tools/test.py
    for key in ['val_dataloader', 'val_cfg', 'val_evaluator', 'test_dataloader', 'test_cfg', 'test_evaluator']:
        cfg[key] = None

    optimizer = _cd(cfg.optimizer)
    paramwise_cfg = optimizer.pop('paramwise_cfg', None)
    cfg.optim_wrapper = ConfigDict(type='OptimWrapper', optimizer=optimizer)
    if paramwise_cfg is not None:
        cfg.optim_wrapper.paramwise_cfg = paramwise_cfg
    optimizer_config = cfg.get('optimizer_config', None) or {}
    grad_clip = optimizer_config.get('grad_clip', None)
    if grad_clip is not None:
        cfg.optim_wrapper.clip_grad = _cd(grad_clip)
    hook_type = optimizer_config.get('type', 'OptimizerHook')
    if hook_type == 'GradientCumulativeOptimizerHook':
        # loss / N, an optimizer step every N iterations (and at the last one), as mmcv 1.x's hook
        cfg.optim_wrapper.accumulative_counts = optimizer_config.get('cumulative_iters', 1)
    else:
        assert hook_type == 'OptimizerHook', f'optimizer_config.type {hook_type} is not converted'
    fp16 = cfg.get('fp16', None)
    if fp16 is not None:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = fp16.get('loss_scale', 'dynamic')

    lr_config = _cd(cfg.get('lr_config', {}))
    policy = lr_config.get('policy', 'CosineAnnealing')
    assert policy == 'CosineAnnealing', f'lr_config.policy {policy} is not converted'
    assert lr_config.get('warmup', 'linear') in (None, 'linear'), lr_config
    schedulers = []
    warmup_iters = lr_config.get('warmup_iters', 0) if lr_config.get('warmup', None) else 0
    if warmup_iters > 0:
        schedulers.append(dict(type='LinearLR', start_factor=lr_config.get('warmup_ratio', 0.1), end_factor=1.0,
                               by_epoch=False, begin=0, end=warmup_iters))
    if 'min_lr' in lr_config:
        eta = dict(eta_min=lr_config['min_lr'])
    else:
        eta = dict(eta_min_ratio=lr_config.get('min_lr_ratio', 0.0))
    # mmcv 1.x: cosine over all iterations from iteration 0, the warm-up a factor on it
    schedulers.append(dict(type='CosineAnnealingLR', by_epoch=False, begin=0, end=max_iters, T_max=max_iters,
                           **eta))
    cfg.param_scheduler = schedulers

    log_config = cfg.get('log_config', {})
    checkpoint_config = cfg.get('checkpoint_config', None) or {}
    cfg.default_hooks = ConfigDict(
        timer=dict(type='IterTimerHook'),
        logger=dict(type='LoggerHook', interval=log_config.get('interval', 50)),
        param_scheduler=dict(type='ParamSchedulerHook'),
        checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=checkpoint_config.get('interval', max_iters),
                        max_keep_ckpts=checkpoint_config.get('max_keep_ckpts', -1)),
        sampler_seed=dict(type='DistSamplerSeedHook'),
    )
    cfg.log_processor = ConfigDict(by_epoch=False)
    vis_backends = [dict(type='LocalVisBackend')]
    if any(h.get('type') == 'TensorboardLoggerHook' for h in log_config.get('hooks', [])):
        vis_backends.append(dict(type='TensorboardVisBackend'))
    cfg.visualizer = ConfigDict(type='Visualizer', vis_backends=vis_backends)

    cfg.env_cfg = ConfigDict(cudnn_benchmark=cfg.get('cudnn_benchmark', False),
                             dist_cfg=_cd(cfg.get('dist_params', dict(backend='nccl'))))
    cfg.setdefault('randomness', ConfigDict(seed=0))  # the default --seed of the mmcv-1.x tools/train.py
    if cfg.get('SyncBN', False):
        cfg.sync_bn = 'torch'  # nn.SyncBatchNorm.convert_sync_batchnorm as before; mmengine only when distributed
    if cfg.get('resume_from', None):
        cfg.resume = True
        cfg.load_from = cfg.resume_from

    evaluation = _cd(cfg.get('evaluation', {}))
    interval = evaluation.pop('interval', max_iters)
    cfg.legacy_eval_hook_cfg = ConfigDict(
        dataset_cfg=_cd(data.val),
        data_cfg=dict(samples_per_gpu=data.val.get('samples_per_gpu', 1), workers_per_gpu=workers_per_gpu,
                      shuffler_sampler=_cd(data.get('shuffler_sampler', None)),
                      nonshuffler_sampler=_cd(data.get('nonshuffler_sampler', None))),
        eval_kwargs=evaluation,
        interval=interval,
    )

    for key in ['optimizer', 'optimizer_config', 'lr_config', 'runner', 'checkpoint_config', 'log_config',
                'evaluation', 'resume_from', 'workflow', 'dist_params']:
        cfg.pop(key, None)
