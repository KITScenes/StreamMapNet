# StreamMapNet on KITScenes

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | `plugin/configs/kitscenes_480x736_60x30_30e.py` (OpenMMLab 1.x; the 2.x version is on branch `kitscenes-mmengine`) |
| Cameras | the 6 ring cameras (3504 × 2272, JPEG), read through the [kitscenes API](https://github.com/KIT-MRT/kitscenes) by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d), from any copy of the release (zipped, extracted, half-size images) |
| Input | 480 × 736 per camera (aspect kept), as the AV2 60 × 30 m configs |
| Decoding | on the GPU with NVIDIA DALI (`img_decoder = 'dali'` in the configs); `'cpu'` decodes in the dataloader workers |
| ROI | 60 × 30 m around the ego vehicle |
| Classes | 3: `ped_crossing`, `divider`, `boundary` (the converter's MapTR grouping) |
| Labels | [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter) `--profile benchmark`: StreamMapNet-style infos, every 4th frame index per scene (2.5 Hz), road frame (z = 0 on the road) |
| Label recipes | `default` (IMU-refined ego motion, exact cut at the ROI) or `paper-v2.0.0` (the paper's labels); `label_recipe` in the config, the converter's `--labels` |
| Splits | train / val of the default geo split `v2.0.0_default_geosplit`; test without labels (the test GT is not published: submissions go to the benchmark) |
| Schedule | 6 epochs, batch 4 per GPU |
| Evaluation | the project's own evaluation on val, plus a [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) submission (Chamfer AP, 2D: `--dims 2`) on the scored frames |

## Where the code is

The port: `plugin/datasets/kitscenes_dataset.py` (`KITScenesDataset`), the config
`plugin/configs/kitscenes_480x736_60x30_30e.py` (the AV2 60 x 30 m config with the KITScenes data), deferred image
decoding in the image transforms, the format bundle and the mapper, `docker/kitscenes/Dockerfile` and this page.
Info files and GT come from [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter), the
images are read through the kitscenes API by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d),
installed as a pinned release (below).

## Environment

`docker/kitscenes/Dockerfile`: Python 3.9, PyTorch 1.11 (CUDA 11.3), mmcv-full 1.7.0, mmdet 2.28.2,
mmsegmentation 0.30.0, mmdet3d 1.0.0rc6 (upstream), NVIDIA DALI 1.50 (`nvidia-dali-cuda110`), numpy 1.23.5,
shapely 1.8.5, numba 0.56.4, networkx 2.5.1, setuptools 59.5.0, the KITScenes API (`kitscenes[map]` 0.2.0) and kitscenes-mmdet3d 0.2.0. Upstream StreamMapNet uses
Python 3.8 / torch 1.9; the API needs Python >= 3.9. The image installs the pinned releases below (build args `KITSCENES_API_GIT`,
`KITSCENES_GIT`, `KITSCENES_API_REF`, `KITSCENES_MMDET3D_REF`; a wheel in `docker/kitscenes/`: `KITSCENES_API_REQ` /
`KITSCENES_MMDET3D_REQ`):

```bash
docker build -t kitscenes-port/streammapnet:<commit> docker/kitscenes
```

The image holds the environment only; mount the repository and run from its root (`tools/dist_train.sh` puts it
on `PYTHONPATH`). Without docker: StreamMapNet's environment (README) with Python 3.9 and the versions above, plus the
packages of the install section below and, for `img_decoder='dali'`,
`pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda110` (`-cuda120` for CUDA 12).

### Install (pinned releases)

The KITScenes packages come from their release tags: the API from github.com/KIT-MRT/kitscenes, the other packages from
github.com/KITScenes (`KITSCENES_GIT`). The training environment needs the API and kitscenes-mmdet3d:

```bash
KITSCENES_GIT=https://github.com/KITScenes
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-mmdet3d @ git+$KITSCENES_GIT/kitscenes-mmdet3d.git@v0.2.0"
# converting and checking submissions (any Python >= 3.9 environment, not necessarily the training one):
pip install "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0" \
    "kitscenes-map-eval @ git+$KITSCENES_GIT/kitscenes-map-eval.git@v0.2.0"
```

The port imports kitscenes-mmdet3d in one place, `plugin/kitscenes_loading.py` (`import kitscenes_mmdet3d as ksm`, the mmcv-1.x
loader from `kitscenes_mmdet3d.mmcv1`, the torch parts on first use; `source()` prints the version and path). Check the GPU decoders of an environment on real images (< 1 GB of GPU memory):

```bash
python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali   # or kitscenes-mmdet3d-check
```

## Convert

In any Python >= 3.9 environment with the kitscenes API and its map extra (lanelet2), not necessarily the training
one:

```bash
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0"
kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --workers 16
# -> datasets/kitscenes/streammapnet/kitscenes_stream_infos_{train,val}.pkl (every 4th frame index per scene: 2.5 Hz),
#    kitscenes_stream_infos_test.pkl (label-free), maptrv2/, eval/
```

The same layout in the MapTracker, StreamMapNet and GlobalMapNet ports: one converter run, train, val and test
infos side by side (`ann_root` of the config).

- **No empty frames in train and val.** Frames without any GT element are left out (the converter's default,
  `--keep-empty` keeps them), in train and val alike; the converter's eval GT follows the same frames. The mapper
  asserts GT in every sample of a training batch (`StreamMapNet.batch_data`); `KITScenesDataset` refuses training
  infos with such samples at start-up. Across a dropped frame `prev`/`next` link the kept frames (the poses make
  the step exact).
- **Test infos without labels.** For the splits without maps (`test`, `map_change_test`) the converter writes the
  same info files with empty GT and `metadata.has_labels = False` (all frames, no eval GT). They only build
  test-mode datasets: inference and the submission (below), no training, no evaluation.
- **Provenance.** Every info file carries `metadata.labels_id` (a content hash of the split's labels and frames, shared
  with the split's eval GT; it changes with any change of them), `label_recipe`, `num_samples`, `drop_empty`, `has_labels`. The port keys its
  evaluation GT on `labels_id` and sizes its schedule with `num_samples`.
- The stream infos hold every `--stream-interval`-th frame per scene already: keep `interval=1` (a larger interval
  would mix scenes). The GT is in the infos (road frame: x forward, y left, z = 0 on the road), no map extractor is
  involved. The cameras and their order are read from the infos.

## Images: data_root and img_decoder

`data_root` is the KITScenes release root, extracted or zips (same images, the API reads both). The loader
`LoadMultiViewImagesFromKITScenes` decodes the JPEGs according to `img_decoder`. **The code defaults to `cpu`; the
KITScenes config sets `dali`** (one variable at its top, used by the train, val and test pipelines):

| `img_decoder` | dataloader workers | mapper (`BaseMapper.forward`) |
| --- | --- | --- |
| `'dali'` (config) | read the bytes, compute shapes and camera matrices, draw the photometric distortion | decode with NVIDIA DALI on the model's GPU, replay resize, photometric distortion, normalize, pad |
| `'cpu'` (fallback, code default) | read and decode with OpenCV, then the transforms | - |
| `'gpu'` | as `'dali'` | decode with nvJPEG through `kitscenes.decode` (torchvision; leaks GPU memory with CUDA < 11.6: not on this stack) |

- The images are the same up to decoder rounding: on a small subset the deferred pipeline replayed with OpenCV's
  decoder differs from `'cpu'` by at most 0.02 grey levels (mean 2e-4), DALI's decoder by a few grey levels at
  single pixels (`python -m kitscenes_mmdet3d.check`). Camera matrices, `img_shape` and the random draws are
  identical in all modes (`PhotoMetricDistortionMultiViewImage` has the channel swap commented out; the deferred
  path draws none either, `draw_photometric(..., swap=False)`).
- With `'dali'` the workers do almost nothing (~10 ms per sample instead of ~0.4 s); DALI needs ~0.7 GB of GPU
  memory. Each image transform of the pipeline needs a deferred implementation (`supports_deferred_images`):
  `ResizeMultiViewImages`, `PhotoMetricDistortionMultiViewImage`, `Normalize3D`, `PadMultiViewImages`,
  `VectorizeMap` (no image), `FormatBundleMap` (passes the JPEGs as `DataContainer(DeferredJpegs, cpu_only=True)`)
  and `Collect3D`. The dataset refuses another transform in a deferred pipeline at start-up; use `'cpu'` for it.
- Switch to the fallback in the config (`img_decoder = 'cpu'`) or on the command line:
  `--cfg-options data.train.pipeline.1.img_decoder=cpu data.val.pipeline.0.img_decoder=cpu data.test.pipeline.0.img_decoder=cpu`.
  With `'cpu'` budget 4-8 dataloader workers per GPU.
- Check a training environment on its GPU (decodes a few frames with DALI and compares with OpenCV, then checks
  that repeated decoding does not grow the GPU memory):
  `python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali`.
- Start-up checks of `KITScenesDataset` (in the main process, not in a worker): the pipeline (above), the first
  sample's images can be read from `data_root`, a training dataset has GT in every sample.

### Read retries (network mounts)

A failed image read (expired Kerberos ticket, stale file handle, short `PermissionError` of a network file system)
is retried with growing pauses before it ends the training: `read_retry_s` (top of the config, default `None`: the
environment variable `KITSCENES_READ_RETRY_S`, else 600 s; `0`: no retries), e.g. `KITSCENES_READ_RETRY_S=1200` or
`--cfg-options data.train.pipeline.1.read_retry_s=1200`. Retries and recoveries are logged as warnings in the
worker. A missing image still fails within seconds while the data root can be listed (kitscenes-mmdet3d README,
"Read retries").

## Train and evaluate

Set `data_root` and `ann_root` in the config, then as for AV2:

```bash
export NCCL_P2P_DISABLE=1   # only where NCCL peer-to-peer hangs multi-GPU jobs silently
bash tools/dist_train.sh plugin/configs/kitscenes_480x736_60x30_30e.py 8
bash tools/dist_test.sh plugin/configs/kitscenes_480x736_60x30_30e.py work_dirs/kitscenes_480x736_60x30_30e/latest.pth 8 --eval
```

- Train with `tools/dist_train.sh` (also on one GPU): the model uses SyncBN, which needs the process group.
- **Schedule.** 6 epochs by default: a short default, the paper's schedule length (AV2 StreamMapNet: 30); longer
  training usually scores higher; the config's file name keeps
  the AV2 base's `30e`). The config reads `num_train_samples` from `ann_root`'s train infos when it is parsed
  (`metadata.num_samples`): `num_iters_per_epoch = num_train_samples // (num_gpus *
  batch_size)`, single frames for the first sixth, an evaluation and a checkpoint every sixth. Training refuses to
  start when the training dataset has another size (`data.train.ann_file` changed with `--cfg-options` alone, or
  the infos were missing when the config was read: set `ann_root`) and logs the epochs the run makes; with other
  than `num_gpus` GPUs the iterations stay and the epochs change.
- `batch_size` (per GPU) sets `samples_per_gpu` and the size of the streaming memory (`streaming_cfg.batch_size`
  of the mapper and the head): change it in the config file, not with `--cfg-options data.samples_per_gpu=...` alone.
- Streaming: single frames for the first `num_iters_single_frame` iterations, then sequences. The config sets
  `seq_at_num_iters=True` on the sampler: upstream's sampler (`seq_at_num_iters=False`, kept for the AV2 and
  nuScenes configs) starts the sequences only when each scene has handed out all frames of its current shuffled
  pass, i.e. up to one epoch late.
- **Resume** (`--resume-from`): the sampler continues at the runner's iteration (upstream, a resumed run starts the
  single-frame phase again). mmcv 1.7 stores `iter_N.pth` with iteration N - 1, so a resumed run repeats one
  iteration (upstream behaviour), and the sampler's shuffling starts over from its seed.
- **Evaluation** is StreamMapNet's own Chamfer AP (0.5 / 1.0 / 1.5 m, 2D) on the val infos. `VectorEvaluate`
  recognises KITScenes by `KITScenesDataset.is_kitscenes` and keys its GT on the infos' `labels_id`. The GT is collected from the infos each time (seconds); with
  `gt_cache_file` set in `eval_config` it is cached there together with that key and collected again when the key
  differs (a re-conversion). No `tmp_gts_*.pkl` in the working directory. The predictions are paired with the GT
  by token: a GT frame without a prediction or a prediction of another frame is an error, and a submission made on
  infos of another `labels_id` is refused.

### Label recipe and scored frames

`label_recipe = 'default'` at the top of each config (or `'paper-v2.0.0'`) selects the converter output of that
recipe: `labels_out` (`./datasets/kitscenes`) for the default recipe, `labels_out + '_paper-v2.0.0'` for the paper recipe; set
`ann_root` explicitly to use another folder. The datasets refuse infos whose `metadata.label_recipe` differs. The
evaluation and the submission are about the infos' scored frames (`metadata.eval_tokens`, the converter's
`eval_frames` rule; `metadata.frames_id` identifies them): a scored frame without a prediction is an error,
predictions of other frames are ignored and counted, and a submission of other scored frames (`frames_id`) or
labels (`labels_id`) is refused. Training is unaffected.

### Reproducing the paper

StreamMapNet was not in the paper; the switch still reproduces the paper's labels and evaluation frames: convert
with `kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes_paper-v2.0.0 --labels paper-v2.0.0` (lanelet2
`1.2.3+kitscenes3` exactly; poses only, the converter's own cut) and set `label_recipe = 'paper-v2.0.0'`. The paper
scores every 4th sample of the val list (`eval_frames` `list_stride` 4); the model must have predictions for those
frames, so the stream infos of that conversion must contain them (the evaluation refuses scored frames that are not
samples of its infos). The schedule stays 6 epochs (the paper's).

### Test mode: the KITScenes submission

`format_results` (called by `--eval` and `--format-only`) writes, next to StreamMapNet's `submission_vector.json`,
the [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) map submission `submission_kitscenes.json`
(`kitscenes-map-eval/map-pred`: every prediction with its score; `meta` with `classes`, `roi` (60 x 30 m), `ego_frame`
(`road`, the infos' frame), `dims: 2` (x, y), `labels_id`, `label_recipe`, `split`). For the test split, on the
label-free test infos:

```bash
bash tools/dist_test.sh plugin/configs/kitscenes_480x736_60x30_30e.py ${CHECKPOINT} 8 --format-only \
    --cfg-options data.test.ann_file=./datasets/kitscenes/streammapnet/kitscenes_stream_infos_test.pkl \
    --work-dir work_dirs/kitscenes_test
kitscenes-map-eval --pred work_dirs/kitscenes_test/submission_kitscenes.json        # format check, no GT
# val, with the GT: kitscenes-map-eval --gt <converter out>/eval/kitscenes_map_gt_val.json --pred ... --dims 2
```

The predictions are 2D: score them with `--dims 2` (kitscenes-map-eval's default is 3D). The scored frames are
the infos' `metadata.eval_tokens` (the eval GT holds exactly these; by default the stream infos' frames, every 4th
frame index per scene): use the eval GT of the same conversion (the converter's defaults), with the same labels (kitscenes-map-eval refuses a
submission whose `meta.labels_id` / `label_recipe` differ from the GT's).

### CPU checks in docker

On a machine with GPUs, keep the checks off them: `docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --memory 16g
--cpus 8 ...` (`CUDA_VISIBLE_DEVICES=` alone does not hide the devices from the container), data mounted
read-only.

## Differences to the AV2 config

- 6 ring cameras of 3504 x 2272, resized to 480 x 736 (AV2: 7 cameras to 608 x 608): about the same pixels per
  camera, the aspect ratio kept to 0.6 %.
- `LoadMultiViewImagesFromKITScenes` instead of `LoadMultiViewImagesFromFiles`, and the resize before the
  photometric distortion: at full resolution the distortion costs seconds of CPU per sample, at 480 x 736 a few
  tens of milliseconds; the augmentation is the same up to the interpolation order.
- The schedule: 6 epochs instead of 30, the iterations per epoch from the train infos.
- `show_gt` / `show_result` of the base dataset read image files and are not supported.

## Changes to shared code

- `fp16_dattn.py`: a stray `from turtle import forward` removed (needs tkinter).
- `transform.py`, `formating.py`, `vectorize.py`: the deferred branches (`supports_deferred_images`); the CPU path is
  unchanged.
- `base_mapper.py`: `forward` decodes deferred images (train and test) before `forward_train` / `forward_test`.
- `vector_eval.py`: KITScenes recognised by `is_kitscenes` (no file-name switch), its GT keyed on `labels_id`
  (`plugin/datasets/kitscenes_benchmark.py`, the same file in the three ports), predictions paired by token; the AP
  pool workers single-threaded (forked after multi-threaded torch work, as in `tools/test.py --eval` after the
  inference, they deadlocked in `torch.cdist`; also on AV2).
- `plugin/core/apis/mmdet_train.py`: the sampler's iteration set after a resume (as GlobalMapNet); the schedule
  check of the KITScenes config (`check_schedule`).
- `group_sampler.py`: `seq_at_num_iters` (default off, upstream behaviour).

## What was tested

On a small subset of KITScenes (a few train, val and test scenes), with the image of `docker/kitscenes/Dockerfile`:

- CPU: train and val pipelines: `'cpu'` vs the deferred pipeline replayed on the CPU (OpenCV and DALI CPU
  decoders) max 0.021 grey levels, no value above 1; metas and GT identical; extracted root == zip root bit for
  bit. Start-up refusals: a transform without a deferred path with `'dali'`, training infos with an empty sample, a
  wrong `data_root`, cameras out of order, a missing class. Sampler: with `num_iters_to_seq=6` the sequences start
  at iteration 7 (`seq_at_num_iters=True`) vs 111 (upstream).
- `python -m kitscenes_mmdet3d.check --decoders dali` on an RTX 6000 Ada: mean 0.15 / max 3.9 grey levels to
  OpenCV, 62 ms per batch of 12 images, no memory growth, 0.64 GB reserved.
- GPU, `'dali'`, batch 1: 12 training iterations (finite losses, 4.6 GB peak); the streaming memory continued the
  previous frame of the same scene in 7 of 12 iterations (`trans_loss` > 0 there); `tools/dist_train.sh` 1 GPU,
  3 iterations with the evaluation hook; `tools/test.py --eval` on 12 val frames with `'dali'` and `'cpu'`: the same
  predictions (scores within 2e-4).
- Evaluation, for both label recipes: GT as predictions through `format_results` and `VectorEvaluate` gives AP 1
  for every class, and the same submission scores mAP 1 in kitscenes-map-eval (`--dims 2`); kitscenes-map-eval
  refuses it against the GT of another conversion. A GT cache is reused for the same `labels_id` and collected
  again for another. Refused: a scored frame without a prediction, a submission of other `frames_id` /
  `labels_id`, infos of another label recipe, evaluating or training on label-free infos, a wrong `num_samples`;
  predictions of unscored frames are ignored. With `label_recipe = 'paper-v2.0.0'` the `eval_tokens` equal the
  stream infos' samples.
- Schedule: the config reads the train samples from the infos; a training dataset of another size is refused.
- Resume (2 iterations, checkpoint, resume, 2 more; CPU): the sampler's counter follows the runner.
- Test mode: `tools/test.py --format-only` on the label-free test infos wrote `submission_kitscenes.json`;
  `kitscenes-map-eval --pred` accepts it.
- Not tested: a real training, multi-GPU, `'gpu'`.
