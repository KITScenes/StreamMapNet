# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
"""Train a mapper with mmengine's Runner (OpenMMLab 2.x). The mmcv-1.x configs are converted by
``plugin.utils.legacy_config.adapt_legacy_runner_cfg``. One process without ``--launcher`` (one GPU, or the CPU with
``CUDA_VISIBLE_DEVICES=``), or one process per GPU with ``tools/dist_train.sh`` (``--launcher pytorch``)."""
import argparse
import importlib
import os
import os.path as osp
import sys

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..')))

from mmengine.config import Config, DictAction  # noqa: E402
from mmengine.registry import RUNNERS, init_default_scope  # noqa: E402
from mmengine.runner import Runner  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description='Train a mapper')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--resume', nargs='?', type=str, const='auto',
        help='resume from the latest checkpoint in the work dir, or from the given one')
    parser.add_argument(
        '--no-validate', action='store_true',
        help='whether not to evaluate the checkpoint during training')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic', action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none', help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    parser.add_argument(
        '--autoscale-lr', action='store_true',
        help='automatically scale lr with the number of gpus (the configs are for 8)')
    parser.add_argument('--amp', action='store_true', help='automatic mixed precision training')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def import_plugin(cfg, config_path):
    """``plugin = True`` in the config: import ``plugin_dir`` (or the config's directory) as a package; this
    registers the modules. Run from the repository root."""
    if not cfg.get('plugin', False):
        return
    sys.path.append(os.path.abspath('.'))
    plugin_dirs = cfg.get('plugin_dir', None) or osp.dirname(config_path) + '/'
    if not isinstance(plugin_dirs, list):
        plugin_dirs = [plugin_dirs]
    for plugin_dir in plugin_dirs:
        importlib.import_module(osp.dirname(plugin_dir).replace('/', '.'))


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)  # imports custom_imports
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(cfg, args.config)

    from plugin.core.hooks.legacy_val_hook import LegacyValHook
    from plugin.core.hooks.save_latest_hook import SaveLatestCheckpointHook
    from plugin.utils.legacy_config import adapt_legacy_runner_cfg

    adapt_legacy_runner_cfg(cfg)
    if 'num_train_samples' in cfg and cfg.train_dataloader.dataset.get('type') == 'KITScenesDataset':
        # the KITScenes configs compute the schedule from the train infos when they are read
        from plugin.kitscenes_infos import check_train_schedule
        check_train_schedule(cfg.num_train_samples, cfg.train_dataloader.dataset.ann_file)
    init_default_scope(cfg.get('default_scope', 'mmdet3d'))
    cfg.launcher = args.launcher

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])
    cfg.train_dataloader.dataset.work_dir = cfg.work_dir
    cfg.legacy_eval_hook_cfg.dataset_cfg.work_dir = cfg.work_dir

    if args.resume_from is not None:
        cfg.resume = True
        cfg.load_from = args.resume_from
    elif args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume

    cfg.randomness = dict(seed=args.seed, deterministic=args.deterministic)
    if args.autoscale_lr:
        # lr x number of GPUs / 8, as the old --autoscale-lr
        cfg.auto_scale_lr = dict(enable=True, base_batch_size=8 * cfg.train_dataloader.batch_size)
    if args.amp:
        assert cfg.optim_wrapper.type == 'OptimWrapper', cfg.optim_wrapper.type
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'

    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)

    runner.register_hook(SaveLatestCheckpointHook(), priority='VERY_LOW')
    if not args.no_validate:
        runner.register_hook(LegacyValHook(**cfg.legacy_eval_hook_cfg), priority='LOW')

    runner.train()


if __name__ == '__main__':
    main()
