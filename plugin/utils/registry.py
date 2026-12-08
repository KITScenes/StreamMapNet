"""The registries of the mmcv-1.x / mmdet-2.x code base on OpenMMLab 2.x.

mmcv 2.x and mmdet 3.x merged the per-kind registries (backbones, heads, attentions, transformer layers, ...) into
``MODELS`` and the bbox assigners / match costs into ``TASK_UTILS``. All modules of this plugin are registered in
mmdet3d's registries, the configs' default scope (``default_scope = 'mmdet3d'``): mmcv's builders
(``build_attention``, ``build_transformer_layer_sequence``, ...) find them there, mmcv's own modules
(``MultiheadAttention``, ``FFN``, ``BN2d``, ``DCNv2``) through the root registry. mmdet's modules are referenced
with their scope in the configs (``mmdet.ResNet``, ``mmdet.FPN``, ``mmdet.FocalLoss``, ``mmdet.FocalLossCost``,
``mmdet.LearnedPositionalEncoding``).
"""
from mmdet3d.registry import DATA_SAMPLERS, DATASETS, LOOPS, MODELS, TASK_UTILS, TRANSFORMS

# mmcv.cnn.bricks.registry / mmdet.models.builder / mmdet3d.models.builder of mmcv 1.x
ATTENTION = MODELS
FEEDFORWARD_NETWORK = MODELS
POSITIONAL_ENCODING = MODELS
TRANSFORMER_LAYER = MODELS
TRANSFORMER_LAYER_SEQUENCE = MODELS
TRANSFORMER = MODELS
BACKBONES = MODELS
NECKS = MODELS
HEADS = MODELS
LOSSES = MODELS
DETECTORS = MODELS
# mmdet.core.bbox of mmdet 2.x
BBOX_ASSIGNERS = TASK_UTILS
MATCH_COST = TASK_UTILS
# mmdet.datasets.builder of mmdet 2.x
PIPELINES = TRANSFORMS

__all__ = ['DATA_SAMPLERS', 'DATASETS', 'LOOPS', 'MODELS', 'TASK_UTILS', 'TRANSFORMS', 'ATTENTION', 'FEEDFORWARD_NETWORK',
           'POSITIONAL_ENCODING', 'TRANSFORMER_LAYER', 'TRANSFORMER_LAYER_SEQUENCE', 'TRANSFORMER', 'BACKBONES',
           'NECKS', 'HEADS', 'LOSSES', 'DETECTORS', 'BBOX_ASSIGNERS', 'MATCH_COST', 'PIPELINES']
