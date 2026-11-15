"""Conditional 3D DDIM (denoising diffusion implicit model) for wa retrieval.

The model is a conditional 3D U-Net: it predicts the noise added to wa,
conditioned on the radar volume (Ku, Ku-Ka) and the diffusion timestep.
Only inference-time pieces are kept here.
"""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


def get_timestep_embedding(timesteps, embedding_dim):
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


def nonlinearity(x):
    return x * torch.sigmoid(x)


def nearest_multiple(x, divisor=16):
    return ((x + divisor - 1) // divisor) * divisor


class GroupNorm3D(nn.Module):
    def __init__(self, num_groups, num_channels, eps=1e-6):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, num_channels, eps=eps)

    def forward(self, x):
        return self.gn(x)


class Upsample3D(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.conv(x) if self.with_conv else x


class Downsample3D(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2))

    def forward(self, x):
        if self.with_conv:
            x = F.pad(x, (0, 1, 0, 1, 0, 0), mode="constant", value=0)
            return self.conv(x)
        return F.avg_pool3d(x, kernel_size=(1, 2, 2), stride=(1, 2, 2))


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels=None, temb_channels=512, dropout=0.1):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.in_channels, self.out_channels = in_channels, out_channels
        self.norm1 = GroupNorm3D(32, in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.temb_proj = nn.Linear(temb_channels, out_channels)
        self.norm2 = GroupNorm3D(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if in_channels != out_channels:
            self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x, temb):
        h = self.conv1(nonlinearity(self.norm1(x)))
        h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None, None]
        h = self.conv2(self.dropout(nonlinearity(self.norm2(h))))
        if self.in_channels != self.out_channels:
            x = self.shortcut(x)
        return x + h


class AttnBlock3D(nn.Module):
    """Spatial (H, W) self-attention applied independently at each depth."""

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.norm = GroupNorm3D(32, in_channels)
        self.q = nn.Conv3d(in_channels, in_channels, 1)
        self.k = nn.Conv3d(in_channels, in_channels, 1)
        self.v = nn.Conv3d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv3d(in_channels, in_channels, 1)

    def forward(self, x):
        b, c, d, height, width = x.shape
        h_ = self.norm(x)
        q = self.q(h_).reshape(b, c, d, height * width).permute(0, 2, 3, 1)
        k = self.k(h_).reshape(b, c, d, height * width).permute(0, 2, 1, 3)
        v = self.v(h_).reshape(b, c, d, height * width).permute(0, 2, 1, 3).reshape(b * d, c, height * width)

        w_ = torch.bmm(q.reshape(b * d, height * width, c), k.reshape(b * d, c, height * width))
        w_ = F.softmax(w_ * (c ** -0.5), dim=-1)

        h_ = torch.bmm(v, w_.permute(0, 2, 1))
        h_ = h_.reshape(b, d, c, height * width).permute(0, 2, 1, 3).reshape(b, c, d, height, width)
        return x + self.proj_out(h_)


class Model3D(nn.Module):
    def __init__(self, config):
        super().__init__()
        ch = config.model.ch
        out_ch = config.model.out_ch
        ch_mult = tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.image_size
        resamp_with_conv = config.model.resamp_with_conv

        self.ch = ch
        self.temb_ch = ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks

        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            nn.Linear(ch, self.temb_ch),
            nn.Linear(self.temb_ch, self.temb_ch),
        ])
        self.conv_in = nn.Conv3d(in_channels, ch, kernel_size=3, stride=1, padding=1)

        curr_res = resolution
        in_ch_mult = (1,) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block, attn = nn.ModuleList(), nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock3D(block_in, block_out, self.temb_ch, dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock3D(block_in))
            down = nn.Module()
            down.block, down.attn = block, attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample3D(block_in, resamp_with_conv)
                curr_res //= 2
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(block_in, block_in, self.temb_ch, dropout)
        self.mid.attn_1 = AttnBlock3D(block_in)
        self.mid.block_2 = ResnetBlock3D(block_in, block_in, self.temb_ch, dropout)

        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block, attn = nn.ModuleList(), nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(ResnetBlock3D(block_in + skip_in, block_out, self.temb_ch, dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock3D(block_in))
            up = nn.Module()
            up.block, up.attn = block, attn
            if i_level != 0:
                up.upsample = Upsample3D(block_in, resamp_with_conv)
                curr_res *= 2
            self.up.insert(0, up)

        self.norm_out = GroupNorm3D(32, block_in)
        self.conv_out = nn.Conv3d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x, t):
        temb = nonlinearity(self.temb.dense[0](get_timestep_embedding(t, self.ch)))
        temb = self.temb.dense[1](temb)

        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if self.down[i_level].attn:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        h = hs[-1]
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h, temb)), temb)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](torch.cat([h, hs.pop()], dim=1), temb)
                if self.up[i_level].attn:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        return self.conv_out(nonlinearity(self.norm_out(h)))


class ConditionalModel3D(nn.Module):
    """Diffusion network: eps_theta(concat[x_t, condition], t)."""

    def __init__(self, config):
        super().__init__()
        self.model = Model3D(config)
        self.cond_ch = config.model.cond_channels
        self.target_ch = config.model.out_ch

    def forward(self, x_noisy, cond, t):
        return self.model(torch.cat([x_noisy, cond], dim=1), t)


class DDIMSampler:
    def __init__(self, config, depth, height, width, device="cpu"):
        self.config = config
        self.device = torch.device(device)
        self.depth = depth
        self.orig_h, self.orig_w = height, width
        self.pad_h, self.pad_w = nearest_multiple(height), nearest_multiple(width)
        # The released checkpoint was trained on a 208x208 padded grid; attention
        # placement follows that reference grid so the same weights load for any
        # input size (inputs are padded to a multiple of 16 per sample).
        config.data.image_size = int(getattr(config, "reference_grid", 208))

        betas = torch.linspace(
            config.diffusion.beta_start,
            config.diffusion.beta_end,
            config.diffusion.num_diffusion_timesteps,
            dtype=torch.float64,
        ).float()
        self.num_timesteps = len(betas)
        self.alphas_cumprod = (1.0 - betas).cumprod(dim=0).to(self.device)

        self.model = ConditionalModel3D(config).to(self.device)

    def load_checkpoint(self, ckpt_path, use_ema=True):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model_keys = set(self.model.state_dict().keys())

        # The checkpoint stores the plain network under "model" and the EMA
        # shadow under "ema"; the attention tensors only exist in the latter.
        state = {k: v for k, v in ckpt["model"].items() if k in model_keys}
        if use_ema and ckpt.get("ema") is not None:
            for k, v in ckpt["ema"].items():
                if k in model_keys:
                    state[k] = v

        missing = model_keys - set(state.keys())
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameters missing from checkpoint, e.g. {sorted(missing)[:3]}. "
                "Check configs/ddim3d.json against the checkpoint."
            )
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        return ckpt

    def _pad(self, x):
        if x.shape[-2:] == (self.pad_h, self.pad_w):
            return x
        return F.pad(x, (0, self.pad_w - x.shape[-1], 0, self.pad_h - x.shape[-2], 0, 0))

    def _crop(self, x):
        return x[..., : self.orig_h, : self.orig_w]

    def _alpha(self, t):
        if t == -1:
            return torch.tensor(1.0, device=self.device)
        return self.alphas_cumprod[t]

    @torch.no_grad()
    def sample(self, cond, steps=50, eta=0.0):
        """cond: (B, 2, 27, H, W) normalised -> (B, 1, 27, H, W) normalised."""
        cond = self._pad(cond.to(self.device))
        b = cond.shape[0]
        x = torch.randn(b, self.config.model.out_ch, self.depth, self.pad_h, self.pad_w, device=self.device)

        seq = list(range(0, self.num_timesteps, self.num_timesteps // steps))
        seq_next = [-1] + list(seq[:-1])
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = torch.full((b,), i, device=self.device, dtype=torch.long)
            eps = self.model(x, cond, t)

            alpha_cur, alpha_next = self._alpha(i), self._alpha(j)
            pred_x0 = (x - (1 - alpha_cur).sqrt() * eps) / alpha_cur.sqrt()
            c1 = eta * ((1 - alpha_cur / alpha_next) * (1 - alpha_next) / (1 - alpha_cur)).sqrt()
            c2 = ((1 - alpha_next) - c1 ** 2).sqrt()
            x = alpha_next.sqrt() * pred_x0 + c1 * torch.randn_like(x) + c2 * eps

        return self._crop(x)


def build_config(cfg: dict, depth: int, height: int, width: int) -> SimpleNamespace:
    head = dict(
        depth=depth,
        ch=int(cfg["ch"]),
        ch_mult=list(cfg["ch_mult"]),
        num_res_blocks=int(cfg["num_res_blocks"]),
        attn_resolutions=list(cfg["attn_resolutions"]),
        dropout=float(cfg.get("dropout", 0.1)),
        ema=True,
        ema_rate=0.9999,
        resamp_with_conv=True,
        type="simple",
        var_type="fixedlarge",
        in_channels=int(cfg["in_channels"]),
        out_ch=int(cfg["output_channels"]),
        cond_channels=int(cfg["condition_channels"]),
    )
    return SimpleNamespace(
        reference_grid=int(cfg.get("reference_grid", 208)),
        model=SimpleNamespace(**head),
        data=SimpleNamespace(image_size=max(height, width), depth=depth, channels=1),
        diffusion=SimpleNamespace(
            beta_schedule=cfg["beta_schedule"],
            beta_start=float(cfg["beta_start"]),
            beta_end=float(cfg["beta_end"]),
            num_diffusion_timesteps=int(cfg["timesteps"]),
        ),
    )
