"""``mmdet.models.utils.transformer.Transformer`` of mmdet 2.x (removed in mmdet 3.x), the base class of the
transformers here: builds the encoder and decoder; the subclasses implement ``forward`` (and ``init_weights``)."""
from mmcv.cnn.bricks.transformer import build_transformer_layer_sequence
from mmengine.model import BaseModule
from mmengine.model.weight_init import xavier_init


class Transformer(BaseModule):

    def __init__(self, encoder=None, decoder=None, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.encoder = build_transformer_layer_sequence(encoder)
        self.decoder = build_transformer_layer_sequence(decoder)
        self.embed_dims = self.encoder.embed_dims

    def init_weights(self):
        # follow the official DETR to init parameters
        for m in self.modules():
            if hasattr(m, 'weight') and m.weight.dim() > 1:
                xavier_init(m, distribution='uniform')
        self._is_init = True
