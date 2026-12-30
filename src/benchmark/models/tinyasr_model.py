"""Inference-only pure PyTorch implementation of TinyASR Zipformer2 + TDT/LSTM.

Derived from `TelegramMessenger/TinyASR` (`train/zipformer_v9a/`) and `k2-fsa/icefall`
(Apache-2.0 License). Removes training-only dependencies (`k2`, `icefall`, `lhotse`)
so checkpoints load directly from `model.safetensors` with stock PyTorch.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

TDT_MAX_SYM = 5
EOU_TOKEN = 12


def _make_pad_mask(lengths: Tensor, max_len: Optional[int] = None) -> Tensor:
    """Return bool mask of shape (B, T) where True marks padded positions."""
    batch_size = lengths.shape[0]
    if max_len is None:
        max_len = int(lengths.max().item())
    seq_range = torch.arange(0, max_len, device=lengths.device, dtype=lengths.dtype)
    return seq_range.unsqueeze(0).expand(batch_size, max_len) >= lengths.unsqueeze(1)


def _swoosh_l(x: Tensor) -> Tensor:
    """Swoosh-L activation computed in FP32 for numerical stability."""
    xf = x.float()
    return (F.softplus(xf - 4.0) - 0.08 * xf - 0.035).to(x.dtype)


def _swoosh_r(x: Tensor) -> Tensor:
    """Swoosh-R activation computed in FP32 for numerical stability."""
    xf = x.float()
    return (F.softplus(xf - 1.0) - 0.08 * xf - 0.313261687).to(x.dtype)


class _SwooshL(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return _swoosh_l(x)


class _SwooshR(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return _swoosh_r(x)


def _convert_num_channels(x: Tensor, num_channels: int) -> Tensor:
    if num_channels <= x.shape[-1]:
        return x[..., :num_channels]
    pad_shape = list(x.shape)
    pad_shape[-1] = num_channels - x.shape[-1]
    return torch.cat((x, x.new_zeros(pad_shape)), dim=-1)


class BiasNorm(nn.Module):
    """BiasNorm layer matching icefall/Zipformer2 inference behavior."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        bias = self.bias.float()
        log_scale = self.log_scale.float()
        scales = (torch.mean((xf - bias) ** 2, dim=-1, keepdim=True) ** -0.5) * log_scale.exp()
        return (xf * scales).to(x.dtype)


class BypassModule(nn.Module):
    """Learnable per-channel residual bypass scale."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))

    def forward(self, src_orig: Tensor, src: Tensor) -> Tensor:
        return src_orig + (src - src_orig) * self.bypass_scale


class ConvNeXt(nn.Module):
    """ConvNeXt block inside `Conv2dSubsampling`."""

    def __init__(
        self, channels: int, hidden_ratio: int = 3, kernel_size: Tuple[int, int] = (7, 7)
    ) -> None:
        super().__init__()
        padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)
        hidden_channels = channels * hidden_ratio
        self.depthwise_conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            groups=channels,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.pointwise_conv1 = nn.Conv2d(channels, hidden_channels, kernel_size=1)
        self.pointwise_conv2 = nn.Conv2d(hidden_channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        bypass = x
        x = self.depthwise_conv(x)
        x = self.pointwise_conv1(x)
        x = _swoosh_l(x)
        x = self.pointwise_conv2(x)
        return bypass + x


class Conv2dSubsampling(nn.Module):
    """2D convolutional subsampling (100 Hz -> 50 Hz, `(T - 7) // 2` frames)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        layer1_channels: int = 8,
        layer2_channels: int = 32,
        layer3_channels: int = 128,
    ) -> None:
        super().__init__()
        # Keep index positions aligned with training checkpoint (`conv.0`, `conv.4`, `conv.7`).
        self.conv = nn.Sequential(
            nn.Conv2d(1, layer1_channels, kernel_size=3, padding=(0, 1)),
            nn.Identity(),
            nn.Identity(),
            _SwooshR(),
            nn.Conv2d(layer1_channels, layer2_channels, kernel_size=3, stride=2, padding=0),
            nn.Identity(),
            _SwooshR(),
            nn.Conv2d(layer2_channels, layer3_channels, kernel_size=3, stride=(1, 2)),
            nn.Identity(),
            _SwooshR(),
        )
        self.convnext = ConvNeXt(layer3_channels, kernel_size=(7, 7))
        out_width = (((in_channels - 1) // 2) - 1) // 2
        self.out = nn.Linear(out_width * layer3_channels, out_channels)
        self.out_norm = BiasNorm(out_channels)

    def forward(self, x: Tensor, x_lens: Tensor) -> Tuple[Tensor, Tensor]:
        x = self.conv(x.unsqueeze(1))
        x = self.convnext(x)
        b, c, t, f = x.size()
        x = x.transpose(1, 2).reshape(b, t, c * f)
        x = self.out_norm(self.out(x))
        x_lens = (x_lens - 7) // 2
        return x, x_lens


class CompactRelPositionalEncoding(nn.Module):
    """Compact relative positional encoding matching Zipformer2."""

    def __init__(self, embed_dim: int, max_len: int = 2000, length_factor: float = 1.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.length_factor = length_factor
        self.pe: Optional[Tensor] = None
        self._extend_pe(max_len, torch.device("cpu"), torch.float32)

    def _extend_pe(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.pe is not None and self.pe.size(0) >= seq_len * 2 - 1:
            if self.pe.device != device or self.pe.dtype != dtype:
                self.pe = self.pe.to(device=device, dtype=dtype)
            return
        x = torch.arange(-(seq_len - 1), seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        freqs = 1 + torch.arange(self.embed_dim // 2, device=device, dtype=torch.float32)
        compression_length = self.embed_dim**0.5
        x_compressed = (
            compression_length
            * x.sign()
            * ((x.abs() + compression_length).log() - math.log(compression_length))
        )
        length_scale = self.length_factor * self.embed_dim / (2.0 * math.pi)
        x_atan = (x_compressed / length_scale).atan()
        pe = torch.zeros(x.shape[0], self.embed_dim, device=device, dtype=torch.float32)
        pe[:, 0::2] = (x_atan * freqs).cos()
        pe[:, 1::2] = (x_atan * freqs).sin()
        pe[:, -1] = 1.0
        self.pe = pe.to(dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(0)
        self._extend_pe(seq_len, x.device, x.dtype)
        assert self.pe is not None
        mid = self.pe.size(0) // 2
        return self.pe[mid - seq_len + 1 : mid + seq_len].unsqueeze(0)


class RelPositionMultiheadAttentionWeights(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.pos_head_dim = pos_head_dim
        in_proj_dim = (2 * query_head_dim + pos_head_dim) * num_heads
        self.in_proj = nn.Linear(embed_dim, in_proj_dim, bias=True)
        self.linear_pos = nn.Linear(pos_dim, num_heads * pos_head_dim, bias=False)

    def forward(
        self,
        x: Tensor,
        pos_emb: Tensor,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        seq_len, batch_size, _ = x.shape
        h = self.num_heads
        qd = self.query_head_dim
        pd = self.pos_head_dim
        query_dim = qd * h

        proj = self.in_proj(x)
        q = proj[..., :query_dim].reshape(seq_len, batch_size, h, qd).permute(2, 1, 0, 3)
        k = (
            proj[..., query_dim : 2 * query_dim]
            .reshape(seq_len, batch_size, h, qd)
            .permute(2, 1, 3, 0)
        )
        p = proj[..., 2 * query_dim :].reshape(seq_len, batch_size, h, pd).permute(2, 1, 0, 3)

        attn_scores = torch.matmul(q, k)

        pos_proj = self.linear_pos(pos_emb)
        seq_len2 = 2 * seq_len - 1
        pos_proj = pos_proj.reshape(-1, seq_len2, h, pd).permute(2, 0, 3, 1)
        pos_scores = torch.matmul(p, pos_proj)
        pos_scores = pos_scores.as_strided(
            (h, batch_size, seq_len, seq_len),
            (
                pos_scores.stride(0),
                pos_scores.stride(1),
                pos_scores.stride(2) - pos_scores.stride(3),
                pos_scores.stride(3),
            ),
            storage_offset=pos_scores.stride(3) * (seq_len - 1),
        )
        attn_scores = attn_scores + pos_scores

        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(key_padding_mask.unsqueeze(1), -1000.0)

        return torch.softmax(attn_scores, dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, value_head_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, num_heads * value_head_dim, bias=True)
        self.out_proj = nn.Linear(num_heads * value_head_dim, embed_dim, bias=True)

    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        seq_len, batch_size, _ = x.shape
        num_heads = attn_weights.shape[0]
        v = self.in_proj(x).reshape(seq_len, batch_size, num_heads, -1).permute(2, 1, 0, 3)
        out = torch.matmul(attn_weights, v)
        out = out.permute(2, 1, 0, 3).contiguous().view(seq_len, batch_size, -1)
        return self.out_proj(out)


class NonlinAttention(nn.Module):
    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.in_proj = nn.Linear(channels, hidden_channels * 3, bias=True)
        self.out_proj = nn.Linear(hidden_channels, channels, bias=True)

    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        seq_len, batch_size, _ = x.shape
        s, x_val, y = self.in_proj(x).chunk(3, dim=2)
        x_val = x_val * torch.tanh(s)
        num_heads = attn_weights.shape[0]
        x_val = x_val.reshape(seq_len, batch_size, num_heads, -1).permute(2, 1, 0, 3)
        out = torch.matmul(attn_weights, x_val)
        out = out.permute(2, 1, 0, 3).reshape(seq_len, batch_size, -1)
        return self.out_proj(out * y)


class FeedforwardModule(nn.Module):
    def __init__(self, embed_dim: int, feedforward_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, feedforward_dim)
        self.out_proj = nn.Linear(feedforward_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_proj(_swoosh_l(self.in_proj(x)))


class ChunkCausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        half_k = (kernel_size + 1) // 2
        self.causal_conv = nn.Conv1d(
            channels, channels, kernel_size=half_k, groups=channels, padding=0, bias=True
        )
        self.chunkwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            padding=kernel_size // 2,
            bias=True,
        )
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, channels, kernel_size))

    def _get_chunk_scale(self, seq_len: int) -> Tensor:
        left_edge = self.chunkwise_conv_scale[0]
        right_edge = self.chunkwise_conv_scale[1]
        if seq_len < self.kernel_size:
            left_edge = left_edge[:, :seq_len]
            right_edge = right_edge[:, -seq_len:]
        else:
            pad = left_edge.new_zeros((left_edge.shape[0], seq_len - self.kernel_size))
            left_edge = torch.cat((left_edge, pad), dim=-1)
            right_edge = torch.cat((pad, right_edge), dim=-1)
        return 1.0 + (left_edge + right_edge)

    def forward(self, x: Tensor) -> Tensor:
        # Full-context mode (`chunk_size = seq_len`).
        seq_len = x.shape[2]
        left_pad = self.kernel_size // 2
        x_causal = self.causal_conv(F.pad(x, (left_pad, 0)))
        x_chunk = self.chunkwise_conv(x) * self._get_chunk_scale(seq_len)
        return x_chunk + x_causal


class ConvolutionModule(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(channels, 2 * channels)
        self.depthwise_conv = ChunkCausalDepthwiseConv1d(channels, kernel_size)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, x: Tensor, src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        x_val, s = self.in_proj(x).chunk(2, dim=2)
        x_val = (x_val * torch.sigmoid(s)).permute(1, 2, 0)  # (B, C, T)
        if src_key_padding_mask is not None:
            x_val = x_val.masked_fill(src_key_padding_mask.unsqueeze(1), 0.0)
        x_val = self.depthwise_conv(x_val).permute(2, 0, 1)  # (T, B, C)
        return self.out_proj(_swoosh_r(x_val))


class Zipformer2EncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        value_head_dim: int,
        feedforward_dim: int,
        cnn_module_kernel: int,
    ) -> None:
        super().__init__()
        self.bypass = BypassModule(embed_dim)
        self.bypass_mid = BypassModule(embed_dim)
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))
        self.self_attn_weights = RelPositionMultiheadAttentionWeights(
            embed_dim, pos_dim, num_heads, query_head_dim, pos_head_dim
        )
        self.self_attn1 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.self_attn2 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.feed_forward1 = FeedforwardModule(embed_dim, (feedforward_dim * 3) // 4)
        self.feed_forward2 = FeedforwardModule(embed_dim, feedforward_dim)
        self.feed_forward3 = FeedforwardModule(embed_dim, (feedforward_dim * 5) // 4)
        self.nonlin_attention = NonlinAttention(embed_dim, (3 * embed_dim) // 4)
        self.conv_module1 = ConvolutionModule(embed_dim, cnn_module_kernel)
        self.conv_module2 = ConvolutionModule(embed_dim, cnn_module_kernel)
        self.norm = BiasNorm(embed_dim)

    def forward(
        self,
        src: Tensor,
        pos_emb: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        src_orig = src
        attn_weights = self.self_attn_weights(src, pos_emb, key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward1(src)
        src = src + self.nonlin_attention(src, attn_weights[0:1])
        src = src + self.self_attn1(src, attn_weights)
        src = src + self.conv_module1(src, src_key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward2(src)
        src = self.bypass_mid(src_orig, src)
        src = src + self.self_attn2(src, attn_weights)
        src = src + self.conv_module2(src, src_key_padding_mask=src_key_padding_mask)
        src = src + self.feed_forward3(src)
        src = self.norm(src)
        return self.bypass(src_orig, src)


class Zipformer2Encoder(nn.Module):
    def __init__(self, layer_fn, num_layers: int, pos_dim: int) -> None:
        super().__init__()
        self.encoder_pos = CompactRelPositionalEncoding(pos_dim)
        self.layers = nn.ModuleList([layer_fn() for _ in range(num_layers)])

    def forward(self, src: Tensor, src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        pos_emb = self.encoder_pos(src)
        out = src
        for layer in self.layers:
            out = layer(out, pos_emb, src_key_padding_mask=src_key_padding_mask)
        return out


class SimpleDownsample(nn.Module):
    def __init__(self, downsample: int) -> None:
        super().__init__()
        self.downsample = downsample
        self.bias = nn.Parameter(torch.zeros(downsample))

    def forward(self, src: Tensor) -> Tensor:
        seq_len, batch_size, channels = src.shape
        ds = self.downsample
        d_seq_len = (seq_len + ds - 1) // ds
        pad = d_seq_len * ds - seq_len
        if pad > 0:
            src = torch.cat((src, src[-1:].expand(pad, batch_size, channels)), dim=0)
        src = src.reshape(d_seq_len, ds, batch_size, channels)
        weights = self.bias.softmax(dim=0).unsqueeze(-1).unsqueeze(-1)
        return (src * weights).sum(dim=1)


class SimpleUpsample(nn.Module):
    def __init__(self, upsample: int) -> None:
        super().__init__()
        self.upsample = upsample

    def forward(self, src: Tensor) -> Tensor:
        seq_len, batch_size, channels = src.shape
        return src.unsqueeze(1).expand(seq_len, self.upsample, batch_size, channels).reshape(
            seq_len * self.upsample, batch_size, channels
        )


class DownsampledZipformer2Encoder(nn.Module):
    def __init__(self, encoder: Zipformer2Encoder, dim: int, downsample: int) -> None:
        super().__init__()
        self.downsample_factor = downsample
        self.downsample = SimpleDownsample(downsample)
        self.encoder = encoder
        self.upsample = SimpleUpsample(downsample)
        self.out_combiner = BypassModule(dim)

    def forward(self, src: Tensor, src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        src_orig = src
        x = self.downsample(src)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.upsample(x)[: src_orig.shape[0]]
        return self.out_combiner(src_orig, x)


class Zipformer2(nn.Module):
    def __init__(self, rc: Dict[str, Any]) -> None:
        super().__init__()
        n_stacks = int(rc["n_stacks"])
        pos_dim = int(rc["pos_dim"])
        self.downsampling_factor = [int(rc[f"downsampling_factor.{i}"]) for i in range(n_stacks)]
        self.encoder_dim = [int(rc[f"encoder_dim.{i}"]) for i in range(n_stacks)]
        encoders: List[nn.Module] = []
        for i in range(n_stacks):
            dim = self.encoder_dim[i]
            ds = self.downsampling_factor[i]
            num_layers = int(rc[f"num_encoder_layers.{i}"])
            ff_dim = int(rc[f"feedforward_dim.{i}"])
            n_heads = int(rc[f"num_heads.{i}"])
            qd = int(rc[f"query_head_dim.{i}"])
            vd = int(rc[f"value_head_dim.{i}"])
            pd = int(rc[f"pos_head_dim.{i}"])
            kernel = int(rc[f"cnn_module_kernel.{i}"])

            def _make_layer(
                d=dim,
                nh=n_heads,
                q=qd,
                p=pd,
                v=vd,
                ff=ff_dim,
                k=kernel,
            ) -> Zipformer2EncoderLayer:
                return Zipformer2EncoderLayer(d, pos_dim, nh, q, p, v, ff, k)

            enc = Zipformer2Encoder(_make_layer, num_layers, pos_dim)
            if ds == 1:
                encoders.append(enc)
            else:
                encoders.append(DownsampledZipformer2Encoder(enc, dim, ds))
        self.encoders = nn.ModuleList(encoders)
        self.downsample_output = SimpleDownsample(2)

    def _get_full_dim_output(self, outputs: List[Tensor]) -> Tensor:
        output_pieces = [outputs[-1]]
        cur_dim = self.encoder_dim[-1]
        for i in range(len(self.encoder_dim) - 2, -1, -1):
            d = self.encoder_dim[i]
            if d > cur_dim:
                output_pieces.append(outputs[i][..., cur_dim:d])
                cur_dim = d
        return torch.cat(output_pieces, dim=-1)

    def forward(
        self, x: Tensor, x_lens: Tensor, src_key_padding_mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        outputs: List[Tensor] = []
        for i, module in enumerate(self.encoders):
            ds = self.downsampling_factor[i]
            x = _convert_num_channels(x, self.encoder_dim[i])
            mask = None if src_key_padding_mask is None else src_key_padding_mask[..., ::ds]
            x = module(x, src_key_padding_mask=mask)
            outputs.append(x)
        x = self._get_full_dim_output(outputs)
        x = self.downsample_output(x)
        return x, (x_lens + 1) // 2


class TinyASRDecoder(nn.Module):
    """Stateless conv prediction network with optional gated LSTM."""

    def __init__(
        self,
        vocab_size: int,
        decoder_dim: int,
        blank_id: int,
        context_size: int,
        lstm_hidden: int = 0,
    ) -> None:
        super().__init__()
        self.blank_id = blank_id
        self.context_size = context_size
        self.lstm_hidden = lstm_hidden
        self.embedding = nn.Embedding(vocab_size, decoder_dim)
        if context_size > 1:
            self.conv = nn.Conv1d(
                decoder_dim,
                decoder_dim,
                kernel_size=context_size,
                padding=0,
                groups=decoder_dim // 4,
                bias=False,
            )
        else:
            self.conv = nn.Identity()
        if lstm_hidden:
            self.lstm = nn.LSTM(decoder_dim, lstm_hidden, batch_first=True)
            self.lstm_proj = nn.Linear(lstm_hidden, decoder_dim, bias=False)
            self.lstm_gate_m = nn.Module()
            self.lstm_gate_m.register_parameter("g", nn.Parameter(torch.zeros(())))

    def step_conv(self, ctx: Tensor) -> Tensor:
        """Compute conv branch for `ctx` of shape (B, context_size)."""
        emb = self.embedding(ctx)
        if self.context_size > 1:
            emb = self.conv(emb.permute(0, 2, 1)).permute(0, 2, 1)
            emb = F.relu(emb)
        return emb.squeeze(1)

    def init_lstm_state(self, device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """Run LSTM over initial blank token to match training `[blank] + labels`."""
        z = torch.zeros(1, 1, self.lstm_hidden, device=device, dtype=dtype)
        blank = torch.full((1, 1), self.blank_id, device=device, dtype=torch.long)
        _, (h, c) = self.lstm(self.embedding(blank), (z, z))
        return h, c

    def step_lstm(
        self, token_id: int, state: Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        tok = torch.tensor([[token_id]], device=state[0].device, dtype=torch.long)
        _, (h, c) = self.lstm(self.embedding(tok), state)
        proj = self.lstm_gate_m.g * self.lstm_proj(h[0])
        return proj.squeeze(0), (h, c)


class TinyASRJoiner(nn.Module):
    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        joiner_dim: int,
        vocab_size: int,
        num_durations: int = 0,
    ) -> None:
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, joiner_dim)
        self.decoder_proj = nn.Linear(decoder_dim, joiner_dim)
        self.output_linear = nn.Linear(joiner_dim, vocab_size)
        self.duration_linear = nn.Linear(joiner_dim, num_durations) if num_durations else None


class TinyASRZipformerModel(nn.Module):
    """Inference-only TinyASR Zipformer2 + TDT/LSTM model."""

    def __init__(
        self,
        runtime_config: Dict[str, Any],
        *,
        vocab_size: int,
        lang_embed_rows: int = 16,
        has_lang_dec: bool = False,
        lstm_hidden: int = 0,
        num_durations: int = 0,
        num_mel_bins: int = 80,
    ) -> None:
        super().__init__()
        n_stacks = int(runtime_config["n_stacks"])
        enc_dim_0 = int(runtime_config["encoder_dim.0"])
        enc_out_dim = max(int(runtime_config[f"encoder_dim.{i}"]) for i in range(n_stacks))
        dec_dim = int(runtime_config["decoder_dim"])
        joiner_dim = int(runtime_config["joiner_dim"])
        context_size = int(runtime_config["context"])
        self.blank_id = int(runtime_config["blank"])
        self.context_size = context_size
        self.num_durations = num_durations

        self.encoder_embed = Conv2dSubsampling(num_mel_bins, enc_dim_0)
        self.encoder = Zipformer2(runtime_config)
        self.lang_embed = nn.Embedding(lang_embed_rows, enc_dim_0)
        self.lang_dec = nn.Embedding(lang_embed_rows, dec_dim) if has_lang_dec else None
        self.decoder = TinyASRDecoder(
            vocab_size=vocab_size,
            decoder_dim=dec_dim,
            blank_id=self.blank_id,
            context_size=context_size,
            lstm_hidden=lstm_hidden,
        )
        self.joiner = TinyASRJoiner(
            encoder_dim=enc_out_dim,
            decoder_dim=dec_dim,
            joiner_dim=joiner_dim,
            vocab_size=vocab_size,
            num_durations=num_durations,
        )

    def forward_encoder(
        self, feats: Tensor, feat_lens: Tensor, lang_idx: int = 0
    ) -> Tuple[Tensor, Tensor]:
        x, x_lens = self.encoder_embed(feats, feat_lens)
        lang_vec = self.lang_embed.weight[lang_idx].to(dtype=x.dtype)
        x = x + lang_vec.view(1, 1, -1)
        pad_mask = _make_pad_mask(x_lens, max_len=x.size(1))
        enc_out, enc_lens = self.encoder(x.permute(1, 0, 2), x_lens, src_key_padding_mask=pad_mask)
        return enc_out.permute(1, 0, 2), enc_lens

    def _compute_dec_proj(
        self,
        ctx_list: List[int],
        lstm_state: Optional[Tuple[Tensor, Tensor]],
        lang_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        ctx = torch.tensor([ctx_list], device=device, dtype=torch.long)
        y = self.decoder.step_conv(ctx)[0]
        if self.decoder.lstm_hidden and lstm_state is not None:
            h = lstm_state[0][0, 0]
            lstm_part = self.decoder.lstm_gate_m.g * self.decoder.lstm_proj(h)
            y = y + lstm_part
        if self.lang_dec is not None:
            y = y + self.lang_dec.weight[lang_idx].to(dtype=y.dtype)
        return self.joiner.decoder_proj(y).to(dtype=dtype)

    @torch.inference_mode()
    def greedy_decode_single(self, enc_out: Tensor, enc_len: int, lang_idx: int = 0) -> List[int]:
        """Greedy TDT (or RNN-T) decode for a single utterance of shape (T, C)."""
        if enc_len <= 0:
            return []
        device = enc_out.device
        dtype = enc_out.dtype
        enc_proj = self.joiner.encoder_proj(enc_out[:enc_len])  # (T, joiner_dim)

        ctx = [self.blank_id] * self.context_size
        lstm_state = (
            self.decoder.init_lstm_state(device, dtype) if self.decoder.lstm_hidden else None
        )
        dec_proj = self._compute_dec_proj(ctx, lstm_state, lang_idx, device, dtype)

        tokens: List[int] = []
        has_tdt = self.joiner.duration_linear is not None
        t = 0
        zero_dur_run = 0
        max_sym_per_frame = 5
        sym_on_frame = 0

        while t < enc_len:
            h = torch.tanh(enc_proj[t] + dec_proj)
            logits = self.joiner.output_linear(h)
            tok_id = int(logits.argmax().item())

            if has_tdt:
                assert self.joiner.duration_linear is not None
                dur_logits = self.joiner.duration_linear(h)
                if tok_id == self.blank_id:
                    step = 1 + int(dur_logits[1:].argmax().item())
                    zero_dur_run = 0
                else:
                    step = int(dur_logits.argmax().item())
                    tokens.append(tok_id)
                    ctx = (ctx + [tok_id])[-self.context_size :]
                    if lstm_state is not None:
                        _, lstm_state = self.decoder.step_lstm(tok_id, lstm_state)
                    dec_proj = self._compute_dec_proj(ctx, lstm_state, lang_idx, device, dtype)
                    if step == 0:
                        zero_dur_run += 1
                        if zero_dur_run >= TDT_MAX_SYM:
                            step = 1
                            zero_dur_run = 0
                    else:
                        zero_dur_run = 0
                t += step
            else:
                if tok_id == self.blank_id or sym_on_frame >= max_sym_per_frame:
                    t += 1
                    sym_on_frame = 0
                else:
                    tokens.append(tok_id)
                    sym_on_frame += 1
                    ctx = (ctx + [tok_id])[-self.context_size :]
                    if lstm_state is not None:
                        _, lstm_state = self.decoder.step_lstm(tok_id, lstm_state)
                    dec_proj = self._compute_dec_proj(ctx, lstm_state, lang_idx, device, dtype)

        return tokens
