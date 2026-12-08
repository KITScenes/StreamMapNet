"""The evaluation during training of mmcv 1.x (``EvalHook`` / ``CustomDistEvalHook``) on mmengine (after HRDX's
``LegacyValHook``): every ``interval`` iterations the val dataset is run with ``custom_multi_gpu_test`` (each rank
its scenes, in order) and evaluated with the dataset's own ``evaluate`` on rank 0."""
import os.path as osp

import torch.distributed as dist
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from torch.nn.modules.batchnorm import _BatchNorm

from plugin.core.apis.test import custom_multi_gpu_test
from plugin.datasets.builder import build_dataloader
from plugin.utils.registry import DATASETS


@HOOKS.register_module()
class LegacyValHook(Hook):
    """Args:
        dataset_cfg (dict): the val dataset (``data.val``).
        data_cfg (dict): ``samples_per_gpu`` (1), ``workers_per_gpu``, ``nonshuffler_sampler`` (the distributed
            sampler that keeps whole scenes on one rank).
        eval_kwargs (dict): passed to ``dataset.evaluate`` (``evaluation`` without ``interval``).
        interval (int): evaluate after every ``interval``-th iteration.
        broadcast_bn_buffer (bool): broadcast rank 0's BatchNorm statistics before evaluating (as mmcv 1.x).
    """

    priority = 'LOW'

    def __init__(self, dataset_cfg, data_cfg, eval_kwargs=None, interval=1, broadcast_bn_buffer=True):
        self.dataset_cfg = dataset_cfg
        self.data_cfg = data_cfg
        self.eval_kwargs = dict(eval_kwargs or {})
        self.interval = max(1, int(interval))
        self.broadcast_bn_buffer = broadcast_bn_buffer
        self.dataloader = None

    def before_train(self, runner):
        cfg = dict(self.dataset_cfg, test_mode=True)
        if cfg.get('work_dir', None) is None:
            cfg['work_dir'] = runner.work_dir  # the submission file goes there, as with the old tools/train.py
        cfg.pop('samples_per_gpu', None)
        dataset = DATASETS.build(cfg)
        self.dataloader = build_dataloader(
            dataset,
            samples_per_gpu=self.data_cfg.get('samples_per_gpu', 1),
            workers_per_gpu=self.data_cfg.get('workers_per_gpu', 0),
            dist=runner.distributed,
            shuffle=False,
            shuffler_sampler=self.data_cfg.get('shuffler_sampler', None),
            nonshuffler_sampler=self.data_cfg.get('nonshuffler_sampler', None))

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.every_n_train_iters(runner, self.interval):
            self._do_evaluate(runner)

    def _do_evaluate(self, runner):
        model = runner.model
        if self.broadcast_bn_buffer and runner.distributed:
            for _, module in model.named_modules():
                if isinstance(module, _BatchNorm) and module.track_running_stats:
                    dist.broadcast(module.running_var, 0)
                    dist.broadcast(module.running_mean, 0)
        results = custom_multi_gpu_test(model, self.dataloader, tmpdir=osp.join(runner.work_dir, '.eval_hook'))
        model.train()
        if runner.rank != 0:
            return
        eval_res = self.dataloader.dataset.evaluate(results, logger=runner.logger, **self.eval_kwargs)
        runner.logger.info(f'Iter(val) [{runner.iter + 1}] ' +
                           ', '.join(f'{k}: {v}' for k, v in eval_res.items() if isinstance(v, (int, float))))
        scalars = {f'val/{k}': v for k, v in eval_res.items() if isinstance(v, (int, float))}
        if scalars:
            runner.visualizer.add_scalars(scalars, step=runner.iter + 1)
