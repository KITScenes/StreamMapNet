# KITScenes, 60 x 30 m: the AV2 config with the KITScenes data (docs/kitscenes.md).
# Differences: 6 ring cameras of 3504 x 2272 resized to 480 x 736 (about AV2's 608 x 608 pixels per camera, aspect
# kept), images read through the kitscenes API, resize before the photometric distortion (cheap at 480 x 736,
# seconds per sample at full resolution), 6 epochs with the iterations from the KITScenes train infos.
_base_ = ['./av2_newsplit_608_60x30_30e.py']

custom_imports = dict(imports=['plugin.datasets.kitscenes_dataset'], allow_failed_imports=False)
import pickle  # noqa: E402  (the schedule below follows the train infos; standard library only: every tool
# reads this config, from any directory)

data_root = '/data/kitscenes'  # KITScenes release root, extracted or zips
# label recipe of the infos: 'default', or 'paper-v2.0.0' to reproduce the paper (docs/kitscenes.md, "Reproducing the
# paper"); it selects the label folder below and the dataset refuses infos converted with another recipe
label_recipe = 'default'
# kitscenes-map-converter output folder (its OUT; it writes streammapnet/ etc. into it), converted with its
# defaults (frames without GT left out of train and val: the mapper asserts GT in every training sample, the dataset
# refuses samples without GT at start-up); the paper recipe's folder is OUT + '_paper-v2.0.0'
labels_out = './datasets/kitscenes'
ann_root = labels_out + ('' if label_recipe == 'default' else '_' + label_recipe) + '/streammapnet/'  # or a folder
train_infos = ann_root + 'kitscenes_stream_infos_train.pkl'
val_infos = ann_root + 'kitscenes_stream_infos_val.pkl'
# tools/test.py: --eval on the val infos; a test-split submission (--format-only) from the label-free test infos
# (kitscenes_stream_infos_test.pkl, metadata.has_labels = False): set test_infos to them (docs/kitscenes.md)
test_infos = val_infos
# Camera JPEGs: 'dali' decodes them on the training GPU with NVIDIA DALI (the dataloader workers only read the bytes;
# the model's data preprocessor decodes and replays resize, photometric distortion, normalisation and padding).
# 'cpu' is the fallback: it decodes in the dataloader workers (OpenCV), needs no DALI and works with any pipeline.
# Same images up to decoder rounding (docs/kitscenes.md). Change it here: the pipelines below are built from it.
img_decoder = 'dali'
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600

img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
img_size = (480, 736)  # H, W
num_cams = 6

num_gpus = 8
batch_size = 4  # per GPU
# samples of the train infos (metadata.num_samples), read with the config; None if the file is not
# there (tools/train.py then refuses, and also when data.train.ann_file holds another number of samples)
try:
    with open(train_infos, 'rb') as _f:
        _infos = pickle.load(_f)
    num_train_samples = _infos['metadata']['num_samples']
    del _f, _infos
except FileNotFoundError:
    num_train_samples = None
del pickle
num_iters_per_epoch = (num_train_samples or 0) // (num_gpus * batch_size)
# 6 epochs: a short default, the paper's schedule length (MapTRv2's AV2 default); longer training usually scores
# higher (StreamMapNet's AV2 config: 30)
num_epochs = 6
total_iters = max(num_iters_per_epoch * num_epochs, 1)
num_iters_single_frame = total_iters // 6  # single frames for the first sixth, as the AV2 config

cat2id = {'ped_crossing': 0, 'divider': 1, 'boundary': 2}
roi_size = (60, 30)
coords_dim = 2
num_points = 20
permute = True
bev_embed_dims = 256
num_feat_levels = 3

meta = dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=False,
            output_format='vector')

model = dict(
    # the streaming memory holds batch_size samples: set from this file's batch_size (the base config's value
    # is fixed when the base is read; samples_per_gpu and the memory must agree)
    streaming_cfg=dict(batch_size=batch_size),
    head_cfg=dict(streaming_cfg=dict(batch_size=batch_size)),
    backbone_cfg=dict(
        transformer=dict(
            num_cams=num_cams,
            encoder=dict(
                transformerlayers=dict(
                    attn_cfgs=[
                        dict(type='TemporalSelfAttention', embed_dims=bev_embed_dims, num_levels=1),
                        dict(
                            type='SpatialCrossAttention',
                            deformable_attention=dict(type='MSDeformableAttention3D', embed_dims=bev_embed_dims,
                                                      num_points=8, num_levels=num_feat_levels),
                            embed_dims=bev_embed_dims,
                            num_cams=num_cams),
                    ])))),
)

train_pipeline = [
    dict(type='VectorizeMap', coords_dim=coords_dim, roi_size=roi_size, sample_num=num_points, normalize=True,
         permute=permute),
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img', 'vectors'], meta_keys=(
        'token', 'ego2img', 'sample_idx', 'ego2global_translation', 'ego2global_rotation', 'img_shape', 'scene_name'))
]

test_pipeline = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img'], meta_keys=(
        'token', 'ego2img', 'sample_idx', 'ego2global_translation', 'ego2global_rotation', 'img_shape', 'scene_name'))
]

eval_config = dict(
    type='KITScenesDataset',
    data_root=data_root,
    label_recipe=label_recipe,
    ann_file=val_infos,
    meta=meta,
    roi_size=roi_size,
    cat2id=cat2id,
    pipeline=[
        dict(type='VectorizeMap', coords_dim=coords_dim, simplify=True, normalize=False, roi_size=roi_size),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors'], meta_keys=['token'])
    ],
    interval=1,
)

data = dict(
    samples_per_gpu=batch_size,
    train=dict(type='KITScenesDataset', data_root=data_root, label_recipe=label_recipe,
               ann_file=train_infos, pipeline=train_pipeline,
               interval=1),
    val=dict(type='KITScenesDataset', data_root=data_root, label_recipe=label_recipe,
               ann_file=val_infos, pipeline=test_pipeline,
             eval_config=eval_config, interval=1),
    test=dict(type='KITScenesDataset', data_root=data_root, label_recipe=label_recipe,
               ann_file=test_infos, pipeline=test_pipeline,
              eval_config=eval_config, interval=1),
    # streaming (sequences of frames) from num_iters_single_frame on, not only after the next shuffled pass
    shuffler_sampler=dict(num_iters_to_seq=num_iters_single_frame, seq_at_num_iters=True),
)

optimizer = dict(lr=5e-4 * (batch_size / 4))
evaluation = dict(interval=total_iters // 6)
checkpoint_config = dict(interval=total_iters // 6)
runner = dict(type='IterBasedRunner', max_iters=total_iters)
