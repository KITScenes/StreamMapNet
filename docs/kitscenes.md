# StreamMapNet on KITScenes (OpenMMLab 2.x)

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | `plugin/configs/kitscenes_480x736_60x30_30e.py` (OpenMMLab 2.x: mmcv 2.1, mmdet3d 1.4; the 1.x version is on branch `kitscenes`) |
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

This branch runs StreamMapNet on OpenMMLab 2.x (mmengine, mmcv 2.x, mmdet 3.x, mmdet3d 1.x); the KITScenes port is
the same as in the mmcv-1.x version: `plugin/datasets/kitscenes_dataset.py` (`KITScenesDataset`), the config
`plugin/configs/kitscenes_480x736_60x30_30e.py` (the AV2 60 x 30 m config with the KITScenes data) and this page.
Info files and GT come from [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter), the
images are read through the kitscenes API by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d)
(`LoadMultiViewImagesFromKITScenes`; installed, pinned by tag in `requirements.txt`). The configs decode
the camera JPEGs on the GPU with NVIDIA DALI, `img_decoder='cpu'` decodes in the dataloader workers (see
[Camera images](#camera-images-img_decoder-gpu-decoding-with-dali)).

## Environment

Python >= 3.9 (the kitscenes API needs it), then:

```bash
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2" mmengine==0.10.5 "setuptools<70" wheel
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html  # prebuilt
pip install mmdet==3.3.0 mmsegmentation==1.2.0 mmdet3d==1.4.0
pip install -r requirements.txt && pip install nuscenes-devkit==1.2.0 --no-deps   # incl. the KITScenes packages
pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda120   # img_decoder='dali' (CUDA 12; -cuda110 for 11)
```

Checked with torch 2.1.2, mmcv 2.1.0, mmengine 0.10.5, mmdet 3.3.0, mmsegmentation 1.2.0, mmdet3d 1.4.0, numpy
1.26.4, Shapely 2.1.2, av2 0.2.1 and nuscenes-devkit 1.2.0 (`--no-deps`: 1.1.9 to 1.1.11 fail at import with matplotlib >= 3.8).

- mmcv 2.1.0: without a prebuilt wheel for the torch / CUDA pair, pip builds the sdist; that needs
  `"setuptools<81"` and `--no-build-isolation` (otherwise `No module named 'pkg_resources'`).
- Multi-GPU on hosts whose GPUs cannot talk peer to peer, NCCL hangs silently: set
  `NCCL_P2P_DISABLE=1` for `tools/dist_train.sh` / `dist_test.sh`.
- CPU-only checks in Docker on a host whose default runtime is nvidia: `-e NVIDIA_VISIBLE_DEVICES=void` (otherwise
  every GPU is visible), `img_decoder='cpu'` and `data.workers_per_gpu=0`.

What changed for 2.x (the model code and the configs' contents stay):

- The configs are mmcv-1.x configs as before; `tools/train.py` converts them to mmengine's runner
  (`plugin/utils/legacy_config.py`): the streaming batch sampler (`InfiniteGroupEachSampleInBatchSampler`), the
  optimizer with `paramwise_cfg` and gradient clipping, the warm-up + cosine schedule, checkpoint / log / evaluation
  intervals, SyncBN, `find_unused_parameters`. mmdet's modules carry their scope in the configs (`mmdet.ResNet`,
  `mmdet.FPN`, `mmdet.FocalLoss`, ...), `default_scope = 'mmdet3d'`.
- The data still comes in mmcv 1.x's `DataContainer`s; the model's data preprocessor (`MapDataPreprocessor`) unwraps
  them as mmcv 1.x's `MMDataParallel` did.
- The evaluation during training is the dataset's own (`LegacyValHook`), every `evaluation.interval` iterations.
  `latest.pth` in the work dir links the newest checkpoint.
- Resuming (`--resume-from`, `--resume`): the train loop (`ResumableIterBasedTrainLoop`, `plugin/core/loops.py`) moves
  the streaming sampler to the resumed iteration without loading the trained batches (mmengine's own loop loads them
  all again) and continues the batch sequence of an uninterrupted run; the augmentation randomness is not restored.

## Camera images: `img_decoder` (GPU decoding with DALI)

The code defaults to `img_decoder='cpu'` everywhere (loader, transforms, data preprocessor, tools); the KITScenes
configs set `'dali'` through one top-level variable, `img_decoder = 'dali'`, that their pipelines' loader uses
(`plugin/configs/kitscenes_480x736_60x30_30e.py`).

| `img_decoder` | dataloader workers | model's data preprocessor (GPU) |
| --- | --- | --- |
| `'cpu'` | read and decode the JPEGs (OpenCV), resize, photometric distortion, `Normalize3D`, pad | moves the tensors |
| `'dali'` (configs) | read the JPEG bytes, compute the shapes and camera matrices (`ego2img`), draw the photometric parameters | decodes with NVIDIA DALI (`fn.decoders.image`, device "mixed"), replays resize, photometric distortion, `Normalize3D`, pad |
| `'gpu'` | as `'dali'` | decodes with nvJPEG through `kitscenes.decode` (torchvision), then as `'dali'` |

- How: the loader (kitscenes-mmdet3d's `mmcv2.LoadMultiViewImagesFromKITScenes`) puts a `DeferredJpeg` per camera
  where the decoded image would be, with its shape; `ResizeMultiViewImages`, `PhotoMetricDistortionMultiViewImage`
  (the same random draws from the same stream in the same order; this family has no channel swap),
  `Normalize3D` and `PadMultiViewImages` record their steps on it; `FormatBundleMap` passes the views on as
  `DataContainer(DeferredJpegs, cpu_only=True)`; `MapDataPreprocessor` (`plugin/models/utils/data_preprocessor.py`) decodes after its scatter (the `cpu_only` chunk of `DeferredJpegs` -> `(B, num_cams, 3, H, W)`). The camera matrices, `img_shape` and everything else
  are computed in the workers exactly as with `'cpu'`.
- Every entry point goes through the data preprocessor (`train_step`, `val_step`, `custom_multi_gpu_test`, `tools/benchmark.py`), so evaluation and tools decode too.
- Start-up checks (dataset construction, main process): a pipeline with a transform that cannot be replayed after
  deferred decoding is refused (`check_dataset_images`), and so is `'dali'` without DALI installed
  (`check_decoders_installed`), instead of failing in a worker or at the first batch.
- Same images up to decoder rounding: DALI decodes part of a batch bit for bit as OpenCV and part with nvJPEG's
  GPU path (up to 4 grey levels at full size); the replay differs from OpenCV's float resize / HSV by ~1e-4 grey
  levels on average, single pixels more where OpenCV's float HSV conversion is discontinuous (V near 0).
- Use `'cpu'` without DALI or a GPU (CPU debugging), for transforms without a deferred implementation, or when the
  dataloader is not the bottleneck. Edit `img_decoder` at the top of the config: the pipelines are built from it
  when the file is read, so `--cfg-options img_decoder=cpu` does not reach them; a single pipeline can be switched
  with e.g. `data.train.pipeline.1.img_decoder=cpu`.
- Check an environment on its GPU (decoders vs OpenCV, the 2.x batch path, memory growth; < 1 GB):

  ```bash
  python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali --mmcv2
  ```

### Read retries

A failed image read (an expired Kerberos ticket on an NFS mount, a stale file handle, a short `PermissionError` of
a network file system) is retried with growing pauses and the dataset is opened again before each retry, 600 s in
total, before the error ends the training; every retry is logged in the worker. Budget: `read_retry_s` of
`LoadMultiViewImagesFromKITScenes` (and `LoadAerialFromKITScenes`) in the config; `None` (default): the environment
variable `KITSCENES_READ_RETRY_S`, else 600; `0`: no retries. A really missing image fails within seconds.

### kitscenes-mmdet3d (installed)

The KITScenes packages are pinned by git tag in `requirements.txt`: the kitscenes API `[map]` 0.2.0 and
kitscenes-mmdet3d 0.2.0 (`kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0`,
`kitscenes-mmdet3d @ git+https://github.com/KITScenes/kitscenes-mmdet3d.git@v0.2.0`). Local
checkouts work too: `pip install <path>/kitscenes[map] <path>/kitscenes-mmdet3d`. The project imports the package in one place,
`plugin/kitscenes_loading.py` (the loaders of `kitscenes_mmdet3d.mmcv2`; the torch parts on first use); which copy
is in use: `python -c "import plugin.kitscenes_loading as k; print(k.source())"`. The datasets register its loaders
(`register_loaders`) and run its start-up checks (`check_dataset`: images, image sizes, image corrections, decoders,
aerial crops, and `check_infos`: info format, classes, ROI, ring cameras, road frame) through
`plugin/kitscenes_infos.py`. Environment check: `python -m kitscenes_mmdet3d.check` (or `kitscenes-mmdet3d-check`).

### Tested

Environment: Python 3.10, torch 2.1.2+cu121, mmcv 2.1.0, mmengine 0.10.5, mmdet 3.3.0, mmdet3d 1.4.0,
nvidia-dali-cuda120 2.4.0; NVIDIA RTX 6000 Ada; a small subset of KITScenes (extracted and zips).

| check | result |
| --- | --- |
| CPU: `'cpu'` vs deferred replayed on the CPU (decoder `"cv2"`), train, 2 batches of 2 through the runner's dataloader (streaming sampler, `dc_collate`) and `MapDataPreprocessor` | 25 M values: mean abs diff 1.4e-4, max 0.017 grey levels; metas, GT, camera matrices identical; extracted and zips alike |
| CPU: test path, 3 val frames | mean 1.6e-4, max 0.03 grey levels |
| CPU: extracted vs zips | bit-identical (train and test) |
| GPU check (`python -m kitscenes_mmdet3d.check ... --mmcv2`) | passed |
| one GPU, `tools/train.py`, batch 1 (`model.streaming_cfg.batch_size=1 model.head_cfg.streaming_cfg.batch_size=1`), 2 workers, 8 iterations, DALI | losses finite (179.2 -> 160.5), 4.5 GB, data_time 0.03 s (cpu decoder 0.29 s), 0.7 s per iteration; the same 8 iterations with the cpu decoder: 179.2 -> 161.1 (same batches; the losses differ by decoder rounding) |
| one GPU, `tools/test.py --eval`, 12 val frames, DALI | 12/12 inferred (~0.1 s/frame), evaluation finishes (mAP 0 after 8 iterations) |

`trans_loss` was 0 in all 8 iterations with either decoder (batch 1 from scratch); not a decoding effect.

CPU checks with kitscenes API 0.2.0, kitscenes-mmdet3d 0.2.0 (`source()` names the installed package) and infos of
kitscenes-map-converter 0.2.0 (train and val stream samples without empty frames, label-free test infos);
`img_decoder='cpu'`, workers 0:

| check | result |
| --- | --- |
| configs load and convert; schedule from the train infos | 6 epochs, `max_iters` = train samples x 6 at 1 GPU x 1; `seq_at_num_iters`; streaming memory = batch size |
| training datasets: a sample without GT, label-free test infos | refused at start-up (`--keep-empty`, `has_labels`) |
| val GT as prediction through the evaluation | AP 1.0 per class, no `tmp_gts_*` file |
| the same infos with a new `labels_id`; a missing or extra token | the old submission refused |
| `kitscenes-map-eval` on the submission vs the converter's val GT at the scored frames (`--dims 2`) | mAP 1.0; paper recipe 0.998 (crosswalks clipped to the ROI) |
| infos of another label recipe; a submission of other scored frames (`frames_id`) | refused |
| `tools/train.py`, 2 iterations, then resume from `iter_1.pth` | same learning rate after the resume ("Resumed the sampler at iteration 1 ... without loading"); sequences from iteration 7 instead of 111 (sampler, `num_iters_to_seq=6`) |
| `tools/test.py --format-only` on the test infos | `submission_kitscenes.json` valid for `kitscenes-map-eval --pred` (no GT); `--eval` refused |

## Convert

In any Python >= 3.9 environment with the kitscenes API and its map extra (lanelet2), not necessarily the
training one:

```bash
pip install "kitscenes[map] @ git+<the kitscenes API>" "git+https://github.com/KITScenes/kitscenes-map-converter"
kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --workers 16
# -> datasets/kitscenes/streammapnet/kitscenes_stream_infos_{train,val}.pkl (every 4th frame: 2.5 Hz), maptrv2/, eval/
kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --workers 16 --splits test   # label-free test infos
```

One label folder for train and val, converted with the converter's default: frames without any GT element are left
out of train **and** val (the eval GT follows the same frames), as for MapTracker / HRDX and GlobalMapNet, so all
evaluate on the same val frames. The mapper asserts GT in every training sample: the dataset refuses training infos
with an empty sample at start-up (`--keep-empty` infos; the message says so). Test splits (`test`,
`map_change_test`) ship no maps: the converter writes the same info files with empty GT and
`metadata.has_labels = False`, for inference and a submission only ([Test split](#test-split-submission)).

The stream infos already hold every `--stream-interval`-th frame per scene: keep `interval=1` in the config (a
larger interval would mix scenes). The GT is in the infos (road frame: x forward, y left, z = 0 on the road), no
map extractor is involved. The cameras and their order are read from the infos.

## Train and evaluate

Set `data_root` (the KITScenes release root, extracted or zips) and `ann_root` in the config; then, from the repo
root:

```bash
C=plugin/configs/kitscenes_480x736_60x30_30e.py
bash tools/dist_train.sh $C 8                     # one process per GPU (torch.distributed.run)
python tools/train.py $C                          # or one process, one GPU (no launcher)
bash tools/dist_test.sh $C work_dirs/kitscenes_480x736_60x30_30e/latest.pth 8 --eval
python tools/test.py $C work_dirs/kitscenes_480x736_60x30_30e/latest.pth --eval   # one process
python tools/test.py $C none --result-path <submission_vector.json>                 # evaluate a result file
```

Schedule: **6 epochs**, a short default matching the paper's schedule length (MapTRv2's AV2 default; StreamMapNet's
AV2 config has 30): longer training usually scores higher. Single frames for the first sixth,
evaluation and checkpoints every sixth. The iterations follow from the train infos, read when the config is read
(`num_train_samples`: `metadata.num_samples`), `num_gpus` (8) and `batch_size` (4);
nothing is hard-coded. `tools/train.py` refuses a schedule computed without the train infos, or for another file than
`data.train.ann_file` (change `ann_root` in the config: `--cfg-options data.train.ann_file=...` does not reach the
schedule). With fewer GPUs the same `max_iters` sees fewer samples (`--autoscale-lr` scales the learning rate by the
number of GPUs / 8). The batch size per GPU is `batch_size` at the top of the config: `data.samples_per_gpu` and the
streaming memories (`model.streaming_cfg.batch_size`, `model.head_cfg.streaming_cfg.batch_size`) follow it (through
`--cfg-options`, change all three); the train set needs at least (number of GPUs x batch size) scenes. The sampler
switches to sequences at `num_iters_to_seq` (`seq_at_num_iters=True`; upstream only after the next shuffled pass,
up to one pass over the data late).

Smoke run on a small set (CPU: `img_decoder='cpu'` in the config, `CUDA_VISIBLE_DEVICES=`):

```bash
python tools/train.py $C --no-validate --cfg-options runner.max_iters=2 checkpoint_config.interval=1 \
  log_config.interval=1 data.workers_per_gpu=0 data.samples_per_gpu=1 model.streaming_cfg.batch_size=1 \
  model.head_cfg.streaming_cfg.batch_size=1
``` Inference takes one sample per process (the streaming memory runs the
scenes in order; with `dist_test.sh` each rank runs whole scenes).

The evaluation is StreamMapNet's own Chamfer AP (0.5 / 1.0 / 1.5 m) on the val infos. No GT cache for KITScenes: the
GT is collected from the info file each time (seconds), keyed on the infos' labels (`metadata.labels_id` of the
conversion). A submission made on the infos of another conversion is refused, and
so is one whose tokens (`<scene>_<frame index:04d>`) differ from the GT's (a missing or an extra sample).
`STREAMMAPNET_EVAL_WORKERS` sets its worker count (default 16).

Next to `submission_vector.json`, `format_results` (`--eval`, `--format-only`) writes a kitscenes-map-eval submission,
`submission_kitscenes.json` (`kitscenes-map-eval/map-pred`: tokens, class names, `roi`, `meta.ego_frame` (road),
`meta.labels_id`, `meta.label_recipe`; 2D points: score it with `kitscenes-map-eval --dims 2`).

**Scored frames.** The evaluation and the submissions use the infos' scored frames, `metadata.eval_tokens` (the
converter's `eval_frames` rule; the same frames for every model on the benchmark: by default per scene every 4th
frame index, the stream infos' frames; the paper recipe every 4th sample of the val list), named by
`metadata.frames_id`. Every scored frame needs a prediction; predictions of other frames stay in the
submission and are ignored (and counted) by the evaluation and by kitscenes-map-eval. The submissions carry `meta.frames_id` (and `meta.eval_frames`); one made for other scored
frames is refused.

## Reproducing the paper

Convert with the paper's label recipe into the folder next to the default one
(`kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes_paper-v2.0.0 --labels paper-v2.0.0`; it needs lanelet2
`1.2.3+kitscenes3`, the converter prints the install command otherwise, and implies the poses without the IMU
refinement), set `label_recipe = 'paper-v2.0.0'` at the top of the config (the folder
follows from `labels_out`; the dataset refuses infos of another recipe), train as above and evaluate: the infos' scored
frames are then the paper's (every 4th sample of the val list). The schedule is the same 6 epochs.

## Test split (submission)

```bash
# test_infos = ann_root + 'kitscenes_stream_infos_test.pkl' in the config (label-free infos)
python tools/test.py $C work_dirs/kitscenes_480x736_60x30_30e/latest.pth --format-only --work-dir work_dirs/test
# -> work_dirs/test/submission_kitscenes.json
kitscenes-map-eval --pred work_dirs/test/submission_kitscenes.json   # format check without GT
```

`--eval` on label-free infos is refused (no GT); training on them too.

## Differences to the AV2 config

- 6 ring cameras of 3504 x 2272, resized to 480 x 736 (AV2: 7 cameras to 608 x 608): about the same pixels per
  camera, the aspect ratio kept to 0.6 %.
- `LoadMultiViewImagesFromKITScenes` instead of `LoadMultiViewImagesFromFiles`, and the resize before the
  photometric distortion: at full resolution the distortion costs seconds of CPU per sample, at 480 x 736 a few
  tens of milliseconds; the augmentation is the same up to the interpolation order.
- The schedule (iterations per epoch) follows the KITScenes train infos, 6 epochs (AV2: 30).
- `show_gt` / `show_result` of the base dataset read image files and are not supported.

## Checked

On a small subset of KITScenes, CPU only, with the environment above (scripts and logs outside the repository):

- all six configs load and build; the train pipeline gives `(6, 3, 480, 736)` images and the GT in the ROI; the GT
  projected with the pipeline's `ego2img` lands on the markings in the front camera; the train dataloader as the
  runner builds it gives each batch slot one scene, frame by frame;
- training steps of batch 2 with GridMask: finite losses and gradients, the streaming memory (BEV and queries,
  `trans_loss`) used from the second consecutive frame on, through `BaseMapper.train_step` (no launcher) and
  `MMDistributedDataParallel.train_step`;
- `tools/train.py` for 2 iterations without a launcher and with `torch.distributed.run` (2 processes, gloo,
  SyncBN off), each with the evaluation hook and checkpoints; `tools/test.py --eval` on 6 val frames, with one
  and with 2 processes;
- the val GT as prediction: AP = 1 for every class; the learning rate per iteration within 0.14 % of mmcv 1.x's.
