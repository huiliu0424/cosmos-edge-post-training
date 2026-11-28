"""Frozen video representations with a staged, exact input VJP.

Encoder/decoder parameters never receive gradients. Recomputing their input
VJPs limits live activations without detaching the generator's four outputs.
"""
from functools import partial
from contextlib import nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class DeterministicResize(torch.autograd.Function):
    """Native antialiased resize, with its separable linear-map adjoint.

The CUDA native backward uses atomic additions and rejects deterministic
mode. Its fixed linear map has an equivalent deterministic matrix VJP.
"""
    weights = {}

    @staticmethod
    def forward(ctx, value):
        if value.shape[-2:] != (256, 256):
            raise ValueError('Expected native view resolution')
        key = str(value.device)
        if key not in DeterministicResize.weights:
            basis = torch.eye(256, dtype=torch.float32).reshape(256, 1, 1, 256)
            weights = F.interpolate(basis, size=(1, 224), mode='bilinear',
                                    align_corners=False, antialias=True)[:, 0, 0].T.contiguous()
            DeterministicResize.weights[key] = weights.to(device=value.device, dtype=torch.float64)
        ctx.save_for_backward(DeterministicResize.weights[key])
        ctx.dtype = value.dtype
        return F.interpolate(value, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)

    @staticmethod
    def backward(ctx, grad):
        weights, = ctx.saved_tensors
        return (weights.T @ grad.double() @ weights).to(ctx.dtype)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def sdpa_attention(self, x):
    b, n, _ = x.shape
    bias = None if self.q_bias is None else torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
    q, k, v = F.linear(x, self.qkv.weight, bias).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0., scale=self.scale)
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, -1)))


class VideoFeatures:
    def __init__(self, model, config, dual, *, checkpointing=True):
        self.checkpointing = checkpointing
        self.timed = lambda name: nullcontext()
        self.cached_rgb = None
        self.vae = model.tokenizer_vision_gen.model
        self.vae.model.requires_grad_(False).eval()
        self.dual = dual
        self.widths = [1024, 1408] if dual else [1024]
        self.encoders = []
        self.identities = []
        for index in range(2 if dual else 1):
            item = config[index]
            if file_sha(item['path']) != item['sha256']:
                raise RuntimeError('Frozen encoder checkpoint changed')
            sys.path.insert(0, item['source'])
            state = torch.load(item['path'], map_location='cpu', weights_only=False, mmap=True)
            if index == 0:
                from src.models.vision_transformer import vit_large
                encoder = vit_large(img_size=(256, 256), patch_size=16, num_frames=64,
                    tubelet_size=2, use_sdpa=True, use_SiLU=False, wide_SiLU=True,
                    uniform_power=False, use_rope=True, use_activation_checkpointing=checkpointing)
                state = {k.replace('module.', '').replace('backbone.', ''): v
                         for k, v in state['target_encoder'].items()}
                # The released checkpoint contains an unused absolute embedding;
                # the official V-JEPA 2 backbone uses RoPE.
                state.pop('pos_embed', None)
            else:
                from models.modeling_pretrain import PretrainVisionTransformerEncoder
                from models.modeling_finetune import Attention
                Attention.forward = sdpa_attention
                encoder = PretrainVisionTransformerEncoder(img_size=224, patch_size=14,
                    embed_dim=1408, depth=40, num_heads=16, mlp_ratio=48/11,
                    qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                    tubelet_size=2, all_frames=16, with_cp=False, init_values=0.)
                state = state.get('model', state.get('module', state))
                state = {k.removeprefix('encoder.'): v for k, v in state.items() if k.startswith('encoder.')}
            encoder.load_state_dict(state, strict=True)
            del state
            self.encoders.append(encoder.requires_grad_(False).eval().to(device='cuda', dtype=torch.bfloat16))
            self.identities.append({k: item[k] for k in ('sha256', 'source_commit')})
        self.mean = torch.tensor([.485, .456, .406], device='cuda').view(1, 3, 1, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device='cuda').view(1, 3, 1, 1, 1)

    def decode(self, z):
        # Bypass ONLY the inference no_grad wrapper, preserving the exact Wan
        # scale, precision and causal cache semantics used by model.decode.
        with self.vae.context:
            value = z if self.vae.is_amp else z.to(self.vae.dtype)
            rgb = self.vae.model.decode(value, self.vae.scale, True)
        return rgb.to(z.dtype)

    def rgb(self, z):
        value = self.decode(z)
        if value.shape != (1, 3, 17, 256, 512):
            raise RuntimeError('Unexpected differentiable decoder geometry')
        # Wan reconstructs RGB in [-1,1]. Never quantize the feature branch.
        return ((value.float()[:, :, 1:] + 1.) / 2.).clamp(0., 1.)

    def parts(self):
        for branch in range(len(self.encoders)):
            for view in range(2):
                for start in ([0] if branch == 0 else range(0, 49, 8)):
                    yield branch, view, start, 64 if branch == 0 else 16

    def encode_part(self, video, branch):
        encoder = self.encoders[branch]
        if branch:
            b, c, t, h, w = video.shape
            video = DeterministicResize.apply(video.transpose(1, 2).reshape(b*t, c, h, w))
            video = video.reshape(b, t, c, 224, 224).transpose(1, 2)
        x = (video - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if branch == 0:
                value = encoder(x)
            else:
                value = encoder.patch_embed(x)
                value = value + encoder.pos_embed.to(value)
                for block in encoder.blocks:
                    value = checkpoint(block, value, use_reentrant=False) if torch.is_grad_enabled() and self.checkpointing else block(value)
                value = encoder.norm(value)
        frames = 32 if branch == 0 else 8
        return value.float().reshape(1, frames, 16, 16, self.widths[branch]).permute(0, 4, 1, 2, 3)

    def counts(self, device):
        value = torch.zeros(32, device=device)
        for start in range(0, 49, 8):
            value[start//2:start//2+8] += 1
        return value.view(1, 1, 32, 1, 1)

    def encode(self, rgb):
        if rgb.shape != (1, 3, 64, 256, 512):
            raise RuntimeError('Both views of all four chunks are required')
        features = rgb.new_zeros(1, 2, sum(self.widths), 32, 16, 16)
        for branch, view, start, frames in self.parts():
            value = self.encode_part(rgb[:, :, start:start+frames, :, view*256:(view+1)*256], branch)
            lo = sum(self.widths[:branch])
            features[:, view, lo:lo+self.widths[branch], start//2:start//2+frames//2] += value
        if self.dual:
            features[:, :, 1024:] /= self.counts(rgb.device).unsqueeze(1)
        return features.flatten(1, 2)

    def input_vjp(self, rgb, gradient):
        result = torch.zeros_like(rgb)
        gradient = gradient.reshape(1, 2, sum(self.widths), 32, 16, 16)
        for branch, view, start, frames in self.parts():
            clip = rgb[:, :, start:start+frames, :, view*256:(view+1)*256].detach().requires_grad_(True)
            lo = sum(self.widths[:branch])
            upstream = gradient[:, view, lo:lo+self.widths[branch], start//2:start//2+frames//2]
            if branch:
                upstream = upstream / self.counts(rgb.device)[:, :, start//2:start//2+frames//2]
            with torch.enable_grad(), self.timed("feature_encoder_input_vjp"):
                value = self.encode_part(clip, branch)
                grad, = torch.autograd.grad(value, clip, upstream)
            result[:, :, start:start+frames, :, view*256:(view+1)*256] += grad
        return result

    def generated(self, blocks):
        return FeatureVJP.apply(self, *blocks)


class FeatureVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, *blocks):
        if len(blocks) != 4:
            raise RuntimeError('Expected four contiguous generated chunks')
        cached = getattr(bank, "cached_rgb", None)
        bank.cached_rgb = None
        rgb = torch.cat([cached[i] if cached is not None and cached[i] is not None else bank.rgb(z) for i, z in enumerate(blocks)], dim=2)
        ctx.bank = bank
        ctx.save_for_backward(rgb, *blocks)
        with getattr(bank, "timed", lambda name: nullcontext())("generated_video_encode"):
            return bank.encode(rgb)

    @staticmethod
    def backward(ctx, upstream):
        rgb, *blocks = ctx.saved_tensors
        gradient = ctx.bank.input_vjp(rgb, upstream)
        result = []
        for index, original in enumerate(blocks):
            z = original.detach().requires_grad_(True)
            with torch.enable_grad(), getattr(ctx.bank, "timed", lambda name: nullcontext())("feature_decoder_input_vjp"):
                value = ctx.bank.rgb(z)
                grad, = torch.autograd.grad(value, z, gradient[:, :, 16*index:16*(index+1)])
            if not torch.isfinite(grad).all() or not grad.abs().max() > 0:
                raise RuntimeError('Frozen representation lost a chunk gradient')
            result.append(grad)
        return (None, *result)
