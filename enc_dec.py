from typing import Any

from torch import nn


class Encoder(nn.Module):
    """编码器-解码器架构的基本编码器接口"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super(Encoder, self).__init__(*args, **kwargs)

    def forward(self, X, *args):
        raise NotImplementedError


class Decoder(nn.Module):
    """编码器-解码器架构的基本编码器接口"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super(Decoder, self).__init__(*args, **kwargs)

    def forward(self, X, state):
        raise NotImplementedError

    def init_state(self, enc_outputs, *args):
        raise NotImplementedError


#@save
class EncoderDecoder(nn.Module):
    """编码器-解码器架构的基类"""
    def __init__(self, encoder, decoder, **kwargs):
        super(EncoderDecoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, dec_X, *args):
        enc_outputs = self.encoder(enc_X, *args)
        dec_state = self.decoder.init_state(enc_outputs, *args)
        return self.decoder(dec_X, dec_state)