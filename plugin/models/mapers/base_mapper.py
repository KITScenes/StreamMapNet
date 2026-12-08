from abc import ABCMeta, abstractmethod
from collections import OrderedDict

import torch
import torch.nn as nn
from mmengine.logging import MMLogger, print_log
from mmengine.model import BaseDataPreprocessor
from mmengine.utils import is_list_of

from plugin.utils.registry import MODELS

MAPPERS = MODELS

class BaseMapper(nn.Module, metaclass=ABCMeta):
    """Base class for mappers.

    A plain ``nn.Module`` with the interface mmengine's runner and model wrappers use: ``data_preprocessor`` (the
    scatter of mmcv 1.x, :class:`MapDataPreprocessor`), ``train_step`` (single process) and ``parse_losses``
    (also used by ``MMDistributedDataParallel.train_step``). ``forward(return_loss=...)`` stays as in mmcv 1.x;
    mmengine's ``mode`` argument is accepted and ignored by ``forward_train``.
    """

    def __init__(self, data_preprocessor=None):
        super(BaseMapper, self).__init__()
        self.fp16_enabled = False
        if data_preprocessor is None:
            data_preprocessor = dict(type='MapDataPreprocessor')
        if isinstance(data_preprocessor, nn.Module):
            self.data_preprocessor = data_preprocessor
        else:
            self.data_preprocessor = MODELS.build(data_preprocessor)

    @property
    def with_neck(self):
        """bool: whether the detector has a neck"""
        return hasattr(self, 'neck') and self.neck is not None

    # TODO: these properties need to be carefully handled
    # for both single stage & two stage detectors
    @property
    def with_shared_head(self):
        """bool: whether the detector has a shared head in the RoI Head"""
        return hasattr(self, 'roi_head') and self.roi_head.with_shared_head

    @property
    def with_bbox(self):
        """bool: whether the detector has a bbox head"""
        return ((hasattr(self, 'roi_head') and self.roi_head.with_bbox)
                or (hasattr(self, 'bbox_head') and self.bbox_head is not None))

    @property
    def with_mask(self):
        """bool: whether the detector has a mask head"""
        return ((hasattr(self, 'roi_head') and self.roi_head.with_mask)
                or (hasattr(self, 'mask_head') and self.mask_head is not None))

    #@abstractmethod
    def extract_feat(self, imgs):
        """Extract features from images."""
        pass

    def forward_train(self, *args, **kwargs):
        pass

    #@abstractmethod
    def simple_test(self, img, img_metas, **kwargs):
        pass

    #@abstractmethod
    def aug_test(self, imgs, img_metas, **kwargs):
        """Test function with test time augmentation."""
        pass

    def init_weights(self, pretrained=None):
        """Initialize the weights in detector.

        Args:
            pretrained (str, optional): Path to pre-trained weights.
                Defaults to None.
        """
        if pretrained is not None:
            logger = MMLogger.get_current_instance()
            print_log(f'load model from: {pretrained}', logger=logger)

    def forward_test(self, *args, **kwargs):
        """
        Args:
        """
        if True:
            self.simple_test()
        else:
            self.aug_test()

    # @auto_fp16(apply_to=('img', ))
    def forward(self, *args, return_loss=True, **kwargs):
        """Calls either :func:`forward_train` or :func:`forward_test` depending
        on whether ``return_loss`` is ``True``.

        Note this setting will change the expected inputs. When
        ``return_loss=True``, img and img_meta are single-nested (i.e. Tensor
        and List[dict]), and when ``resturn_loss=False``, img and img_meta
        should be double nested (i.e.  List[Tensor], List[List[dict]]), with
        the outer list indicating test time augmentations.
        """
        
        if return_loss:
            return self.forward_train(*args, **kwargs)
        else:
            kwargs.pop('rescale')
            return self.forward_test(*args, **kwargs)

    def train_step(self, data, optim_wrapper):
        """One training iteration as mmengine's runner calls it without a launcher (single process): the steps of
        ``MMDistributedDataParallel.train_step``, which runs under ``tools/dist_train.sh``.

        Returns:
            dict: the parsed losses, for the logger.
        """
        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, training=True)
            losses = self(**data, mode='loss')
        parsed_loss, log_vars = self.parse_losses(losses)
        optim_wrapper.update_params(parsed_loss)
        return log_vars

    def parse_losses(self, losses):
        """``(loss, log_vars, num_samples)`` of ``forward_train`` (or a dict of losses) to the total loss and the
        log variables as mmengine's ``BaseModel.parse_losses`` returns them."""
        if isinstance(losses, tuple):
            loss, log_vars, _ = losses
            log_vars = OrderedDict(
                (name, value.detach() if isinstance(value, torch.Tensor)
                 else torch.tensor(value, dtype=torch.float32, device=loss.device))
                for name, value in log_vars.items())
            log_vars['loss'] = loss.detach()
            return loss, log_vars
        if isinstance(losses, dict):
            log_vars = []
            for name, value in losses.items():
                if isinstance(value, torch.Tensor):
                    log_vars.append([name, value.mean()])
                elif is_list_of(value, torch.Tensor):
                    log_vars.append([name, sum(v.mean() for v in value)])
                else:
                    raise TypeError(f'{name} is not a tensor or list of tensors')
            loss = sum(value for key, value in log_vars if 'loss' in key)
            log_vars.insert(0, ['loss', loss])
            return loss, OrderedDict((k, v.detach()) for k, v in log_vars)
        raise TypeError(f'unsupported losses: {type(losses)}')

    def to(self, *args, **kwargs):
        """Also set the data preprocessor's device, as mmengine's ``BaseModel.to`` does: without a DDP wrapper
        nothing else brings the inputs to the model's device."""
        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        if device is not None:
            self._set_device(torch.device(device))
        return super().to(*args, **kwargs)

    def cuda(self, device=None):
        if device is None or isinstance(device, int):
            device = torch.device('cuda', index=device)
        self._set_device(torch.device(device))
        return super().cuda(device)

    def cpu(self):
        self._set_device(torch.device('cpu'))
        return super().cpu()

    def _set_device(self, device):
        def apply_fn(module):
            if isinstance(module, BaseDataPreprocessor):
                module._device = device
        self.apply(apply_fn)

    def val_step(self, data):
        """Inference on a batch of the dataloader (mmengine's ``val_step`` / ``test_step``)."""
        data = self.data_preprocessor(data, training=False)
        return self(**data, return_loss=False, rescale=True)

    def test_step(self, data):
        return self.val_step(data)

    def show_result(self,
                    **kwargs):
        img = None
        return img