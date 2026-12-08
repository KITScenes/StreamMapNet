import os.path as osp

from mmengine.fileio import dump, load
from shapely.geometry import LineString

from plugin.kitscenes_infos import (check_kitscenes_dataset, check_label_recipe, eval_tokens, has_labels, labels_key,
                                    map_submission, register_kitscenes_loaders)
from plugin.kitscenes_loading import iter_transforms, sample_inputs
from plugin.utils.registry import DATASETS, PIPELINES

from .base_dataset import BaseMapDataset

register_kitscenes_loaders(PIPELINES)  # kitscenes-mmdet3d's loaders (kitscenes_mmdet3d.mmcv2)

SUBMISSION_FILE = 'submission_kitscenes.json'


@DATASETS.register_module()
class KITScenesDataset(BaseMapDataset):
    """KITScenes from kitscenes-map-converter's StreamMapNet infos (``kitscenes_stream_infos_<split>.pkl``).

    The GT is the infos' ``annotation`` (road frame, already cropped to the ROI), the images are read through the
    kitscenes API (``LoadMultiViewImagesFromKITScenes``). The infos hold every ``--stream-interval``-th frame of
    a scene already, so keep ``interval=1``.

    ``img_decoder`` of the loader (the configs' top-level variable; kitscenes-mmdet3d, installed, see
    plugin/kitscenes_loading.py): ``'cpu'`` decodes in the workers, ``'dali'`` on the GPU in the model's
    ``MapDataPreprocessor``.

    Start-up checks (at construction, not in a worker or hours into a run): a pipeline with a transform that cannot be
    replayed after deferred decoding and a decoder that is not installed (DALI) are refused, the first sample's
    images must be readable; a training dataset needs GT in every sample (the mapper asserts it in every batch:
    convert with the converter's default, frames without GT left out) and refuses label-free test infos
    (``metadata.has_labels = False``), which are for inference and a submission only.

    ``format_results`` writes StreamMapNet's ``submission_vector.json`` (with the infos' ``labels_key``, checked by
    the evaluation) and a kitscenes-map-eval submission, ``submission_kitscenes.json``.

    Args:
        data_root (str): KITScenes release root (``data/<split>/<scene>``, extracted or zips).
        **kwargs: see :class:`BaseMapDataset`.
    """

    def __init__(self, data_root, label_recipe=None, **kwargs):
        self.data_root = data_root
        self.label_recipe = label_recipe  # the config's; infos of another recipe are refused (None: no check)
        test_mode = kwargs.get('test_mode', False)
        super().__init__(**kwargs)
        self._check_start_up(test_mode)

    def _check_start_up(self, test_mode):
        if self.pipeline is None:
            return
        loads_images = any(type(t).__name__ == 'LoadMultiViewImagesFromKITScenes'
                           for t in iter_transforms(self.pipeline))  # not e.g. the GT-only pipeline of eval_config
        if loads_images and not test_mode:
            if not self.has_labels:
                raise ValueError(f'{self.ann_file}: label-free infos (metadata.has_labels = False, a test split): '
                                 f'for inference and a submission only (tools/test.py --format-only), not training')
            empty = [s['token'] for s in self.samples
                     if not any(len((s.get('annotation') or {}).get(c, [])) for c in self.cat2id)]
            if empty:
                raise ValueError(
                    f'{self.ann_file}: {len(empty)} of {len(self.samples)} samples have no GT element of '
                    f'{list(self.cat2id)} (e.g. {empty[0]}); the mapper trains only on samples with GT: convert the '
                    f'infos with kitscenes-map-converter\'s default (frames without GT left out; not --keep-empty), '
                    f'docs/kitscenes.md')
        if loads_images and test_mode and self.has_labels and self.metadata.get('drop_empty') is False:
            print(f'[kitscenes] {self.ann_file}: converted with the frames without GT (--keep-empty); the other '
                  f'models evaluate on val without them (the converter\'s default)')
        check_kitscenes_dataset(self.data_root, self.samples, self.pipeline, self.ann_file, self.metadata, self.cat2id,
                                self.roi_size)

    def load_annotations(self, ann_file):
        infos = load(ann_file)
        self.samples = infos['samples'][::self.interval]
        self.metadata = dict(infos.get('metadata') or {})
        self.has_labels = has_labels(self.metadata)
        self.labels_key = labels_key(ann_file, self.metadata)
        check_label_recipe(self.label_recipe, self.metadata, ann_file)
        print(f'collected {len(self.samples)} samples from {ann_file} ({self.labels_key}'
              f'{"" if self.has_labels else ", no labels"})')

    def submission_meta(self):
        return dict(labels_key=self.labels_key, labels_id=self.metadata.get('labels_id'),
                    label_recipe=self.metadata.get('label_recipe'), has_labels=self.has_labels,
                    frames_id=self.metadata.get('frames_id'))

    def after_format_results(self, submissions, prefix):
        """Also the kitscenes-map-eval submission (``kitscenes-map-eval/map-pred``): tokens, class names, ROI, the
        infos' ``ego_frame``, ``labels_id`` and ``label_recipe``."""
        id2cat = {v: k for k, v in self.cat2id.items()}
        results = self._scored(load(osp.join(prefix, 'submission_vector.json'))['results'])
        doc = map_submission(results, id2cat, self.metadata, self.roi_size, producer='StreamMapNet',
                             extra_meta=dict(info_file=osp.basename(self.ann_file)))
        out_path = osp.join(prefix, SUBMISSION_FILE)
        dump(doc, out_path)
        print(f'kitscenes-map-eval submission ({len(doc["samples"])} samples, {doc["meta"]["ego_frame"]} frame) '
              f'written to {out_path}')

    def _scored(self, results):
        """*results* (token -> prediction) with the scored frames (``metadata.eval_tokens``) first, in their order,
        then the other predicted frames (kept, as the mmcv-1.x ports: the evaluation ignores them); a scored frame
        without a prediction is an error."""
        scored = eval_tokens(self.metadata, self.ann_file, [s['token'] for s in self.samples])
        missing = [t for t in scored if t not in results]
        if missing:
            raise ValueError(f'no prediction for {len(missing)} of the {len(scored)} scored frames of {self.ann_file} '
                             f'(e.g. {missing[0]})')
        out = {t: results[t] for t in scored}
        out.update((t, r) for t, r in results.items() if t not in out)
        return out

    def evaluate(self, results, logger=None, **kwargs):
        if not self.has_labels:
            raise ValueError(f'{self.ann_file}: label-free infos (a test split) cannot be evaluated; write the '
                             f'submission with tools/test.py --format-only')
        return super().evaluate(results, logger=logger, **kwargs)

    def get_sample(self, idx):
        sample = self.samples[idx]
        k = sample_inputs(sample, self.data_root)
        # element order as in the infos (MapTracker's GT tracks index into it)
        map_geoms = {label: [LineString(pts) for pts in (sample.get('annotation') or {}).get(name, [])]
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
