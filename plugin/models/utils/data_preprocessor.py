import torch
from mmengine.model import BaseDataPreprocessor

from plugin.kitscenes_loading import decode_deferred_batch, has_deferred_batch
from plugin.utils.data_container import DataContainer
from plugin.utils.registry import MODELS


@MODELS.register_module()
class MapDataPreprocessor(BaseDataPreprocessor):
    """What ``MMDataParallel`` / ``MMDistributedDataParallel.scatter`` did with a batch in mmcv 1.x.

    The dataloader collates with the ``DataContainer`` collate (``plugin.datasets.builder.dc_collate``), one chunk of
    ``samples_per_gpu`` samples per process. This unwraps the containers to that chunk, moves its tensors to the
    model's device and leaves ``cpu_only`` containers (``img_metas``, ``vectors``) on the CPU: the model gets
    ``img`` as a ``(B, num_cams, 3, H, W)`` tensor and ``img_metas`` / ``vectors`` as lists of the samples' dicts, as
    under mmcv 1.x. Data that is no ``DataContainer`` is only moved to the device.

    Deferred camera images (``img_decoder='dali'``/``'gpu'`` of ``LoadMultiViewImagesFromKITScenes``,
    plugin/kitscenes_loading.py) arrive as the ``cpu_only`` chunk of ``DeferredJpegs``; after the scatter they are
    decoded on this device and the transforms the workers recorded are replayed (resize, photometric distortion,
    ``Normalize3D``, pad): ``img`` is the ``(B, num_cams, 3, H, W)`` tensor the CPU pipeline gives. Batches without
    deferred images (``img_decoder='cpu'``, the code default) are handled as before.
    """

    def forward(self, data, training=False):
        return self.decode_images(self._scatter(data))

    def decode_images(self, data):
        """Decode the deferred camera images of *data* (scattered) on this device; nothing to do for decoded ones."""
        if has_deferred_batch(data, containers=(DataContainer,)):
            data = decode_deferred_batch(data, self.device, containers=(DataContainer,))
        return data

    def _scatter(self, obj):
        if isinstance(obj, DataContainer):
            if len(obj.data) != 1:
                raise ValueError(f'expected the samples of one process (one chunk), got {len(obj.data)} chunks: '
                                 'collate with samples_per_gpu = the batch size')
            chunk = obj.data[0]
            return chunk if obj.cpu_only else self._to_device(chunk)
        if isinstance(obj, dict):
            return {k: self._scatter(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self._scatter(v) for v in obj)
        return self._to_device(obj)

    def _to_device(self, obj):
        if isinstance(obj, torch.Tensor):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, dict):
            return {k: self._to_device(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self._to_device(v) for v in obj)
        return obj
