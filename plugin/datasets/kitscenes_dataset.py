import mmcv
from mmdet.datasets import DATASETS
from mmdet.datasets.builder import PIPELINES
from shapely.geometry import LineString

from ..kitscenes_loading import iter_transforms, sample_inputs
from . import kitscenes_benchmark as ksb
from .base_dataset import BaseMapDataset

ksb.register_loaders(PIPELINES, framework='mmcv1')  # kitscenes-mmdet3d's loaders, under their names


@DATASETS.register_module()
class KITScenesDataset(BaseMapDataset):
    """KITScenes from kitscenes-map-converter's StreamMapNet infos (``kitscenes_stream_infos_<split>.pkl``).

    The GT is the infos' ``annotation`` (road frame, already cropped to the ROI), the images are read through the
    kitscenes API (``LoadMultiViewImagesFromKITScenes``; ``img_decoder`` 'cpu' decodes in the dataloader workers,
    'dali' / 'gpu' on the model's device). The infos hold every ``--stream-interval``-th frame of a scene already,
    so keep ``interval=1``.

    Start-up checks (here, not in a dataloader worker): a pipeline with deferred decoding replays every image
    transform, the first sample's images can be read from ``data_root``, and a training dataset has GT in every
    sample (the mapper asserts it in each batch: convert the training infos with ``--drop-empty``).

    The evaluation (``VectorEvaluate``) recognises the dataset by ``is_kitscenes`` (not by the file name), scores the
    infos' ``metadata.eval_tokens``, keys its GT on ``labels_key`` (the infos' ``labels_id`` / ``frames_id``;
    ``kitscenes_benchmark``) and pairs the predictions with it by token. ``format_results`` also writes the kitscenes-map-eval submission
    (``submission_kitscenes.json``); with label-free test infos (``metadata.has_labels = False``) that is all test
    mode does (``tools/test.py --format-only``).

    Args:
        data_root (str): KITScenes release root (``data/<split>/<scene>``, extracted or zips).
        label_recipe (str | None): The label recipe the infos must be converted with (the configs' top-level
            ``label_recipe``: ``"default"`` or ``"paper-v2.0.0"``); None: not checked.
        gt_cache_file (str | None): Where the evaluation caches the GT it collects. None (default): not cached (the
            GT is read from the info file in seconds). A cache records the ``labels_key`` it was collected for and is
            collected again for other infos or a new conversion.
        **kwargs: see :class:`BaseMapDataset`.
    """

    is_kitscenes = True  # what the evaluation checks (no file-name switches)

    def __init__(self, data_root, gt_cache_file=None, label_recipe=None, **kwargs):
        self.data_root = data_root
        self.gt_cache_file = gt_cache_file
        self.label_recipe = label_recipe
        test_mode = kwargs.get('test_mode', False)
        self._test_mode = test_mode
        super().__init__(**kwargs)
        self._check_start_up(test_mode)

    def _check_start_up(self, test_mode):
        if self.pipeline is None:
            return
        loads_images = any(type(t).__name__ == 'LoadMultiViewImagesFromKITScenes'
                           for t in iter_transforms(self.pipeline))  # not e.g. the GT-only pipeline of eval_config
        if loads_images and not test_mode:
            empty = [s['token'] for s in self.samples
                     if not any(len(s['annotation'].get(c, [])) for c in self.cat2id)]
            if empty:
                raise ValueError(
                    f'{self.ann_file}: {len(empty)} of {len(self.samples)} samples have no GT element of '
                    f'{list(self.cat2id)} (e.g. {empty[0]}); the mapper trains only on samples with GT: convert '
                    f'without --keep-empty (drop-empty is the kitscenes-map-converter default; docs/kitscenes.md)')
        # kitscenes-mmdet3d's start-up checks: deferred decoding replayable (mmdet3d's Collect3D is image-free), the
        # first sample's images readable, decoders installed, the info file's metadata against this dataset
        ksb.check_dataset(self, self.pipeline)

    def load_annotations(self, ann_file):
        ann = mmcv.load(ann_file)
        self.metadata = ann.get('metadata', {})
        self.labels_key = ksb.labels_key(ann_file, self.metadata)
        self.labels_id = self.metadata['labels_id']
        self.has_labels = self.metadata.get('has_labels', True)
        # label-free test infos only in test mode; eval_config's GT dataset is not in test mode
        ksb.check_infos(ann_file, self.metadata, ann['samples'], test_mode=self._test_mode)
        ksb.check_label_recipe(ann_file, self.metadata, self.label_recipe)
        self.samples = ann['samples'][::self.interval]
        print(f'collected {len(self.samples)} samples from {ann_file} ({self.labels_key})')

    def format_results(self, results, denormalize=True, prefix=None):
        """StreamMapNet's ``submission_vector.json``, with ``labels_id`` / ``labels_key`` in its meta, and the
        kitscenes-map-eval submission ``submission_kitscenes.json`` next to it. *prefix* defaults to the work dir
        (``tools/test.py --format-only`` passes none)."""
        import os.path as osp
        prefix = prefix if prefix is not None else self.work_dir
        if prefix is None:
            raise ValueError('format_results needs a prefix or the dataset\'s work_dir')
        meta = self.meta
        self.meta = dict(meta, labels_id=self.labels_id, labels_key=self.labels_key)
        try:
            out_path = super().format_results(results, denormalize=denormalize, prefix=prefix)
        finally:
            self.meta = meta
        if self.meta['output_format'] == 'vector':
            sub = mmcv.load(out_path)['results']
            ksb.write_submission(ksb.make_submission(self, sub, 'StreamMapNet'), osp.join(prefix, ksb.SUBMISSION_FILE))
        return out_path

    def get_sample(self, idx):
        sample = self.samples[idx]
        k = sample_inputs(sample, self.data_root)
        # element order as in the infos (MapTracker's GT tracks index into it)
        map_geoms = {label: [LineString(pts) for pts in sample['annotation'].get(name, [])]
                     for name, label in self.cat2id.items()}
        return {
            'token': sample['token'],
            'img_refs': k['img_refs'],
            'img_root': k['img_root'],
            'cam_intrinsics': k['cam_intrinsics'],
            'cam_extrinsics': k['cam_extrinsics'],
            'ego2img': k['ego2img'],
            'map_geoms': map_geoms,
            'ego2global_translation': k['ego2global_translation'],
            'ego2global_rotation': k['ego2global_rotation'],
            'sample_idx': idx,
            'scene_name': sample['scene_name'],
        }
