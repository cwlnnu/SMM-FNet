# -*- coding:utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import math
import numpy as np
from functools import partial
from typing import Optional, Callable
from einops import rearrange, repeat
from mamba_ssm import Mamba
from timm.layers import DropPath, to_2tuple, trunc_normal_
try:
	from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
	pass

class FDCSS_Mamba(nn.Module):
	def __init__(
			self,
			d_model,
			d_state=16,
			d_conv=3,
			expand=2,
			dt_rank="auto",
			dt_min=0.001,
			dt_max=0.1,
			dt_init="random",
			dt_scale=1.0,
			dt_init_floor=1e-4,
			dropout=0.,
			conv_bias=True,
			bias=False,
			device=None,
			dtype=None,
			**kwargs,
	):
		factory_kwargs = {"device": device, "dtype": dtype}
		super().__init__()
		self.d_model = d_model
		self.d_state = d_state
		self.d_conv = d_conv
		self.expand = expand
		self.d_inner = int(self.expand * self.d_model)
		self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

		self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
		self.conv2d = nn.Conv2d(
			in_channels=self.d_inner,
			out_channels=self.d_inner,
			groups=self.d_inner,
			bias=conv_bias,
			kernel_size=d_conv,
			padding=(d_conv - 1) // 2,
			**factory_kwargs,
		)
		self.act = nn.SiLU()

		self.x_proj = (
			nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
			nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
			nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
			nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
		)
		self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
		del self.x_proj

		self.dt_projs = (
			self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
						 **factory_kwargs),
			self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
						 **factory_kwargs),
			self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
						 **factory_kwargs),
			self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
						 **factory_kwargs),
		)
		self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
		self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
		del self.dt_projs

		self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
		self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

		self.forward_core = self.forward_corev0

		self.gamma1 = torch.nn.Parameter(torch.Tensor([1.0]))
		self.gamma2 = torch.nn.Parameter(torch.Tensor([1.0]))
		self.gamma3 = torch.nn.Parameter(torch.Tensor([1.0]))
		self.gamma4 = torch.nn.Parameter(torch.Tensor([1.0]))

		self.out_norm = nn.LayerNorm(self.d_inner)
		self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
		self.dropout = nn.Dropout(dropout) if dropout > 0. else None

	@staticmethod
	def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
				**factory_kwargs):
		dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

		# Initialize special dt projection to preserve variance at initialization
		dt_init_std = dt_rank ** -0.5 * dt_scale
		if dt_init == "constant":
			nn.init.constant_(dt_proj.weight, dt_init_std)
		elif dt_init == "random":
			nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
		else:
			raise NotImplementedError

		# Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
		dt = torch.exp(
			torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
		).clamp(min=dt_init_floor)
		# Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
		inv_dt = dt + torch.log(-torch.expm1(-dt))
		with torch.no_grad():
			dt_proj.bias.copy_(inv_dt)
		# Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
		dt_proj.bias._no_reinit = True

		return dt_proj

	@staticmethod
	def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
		# S4D real initialization
		A = repeat(
			torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
			"n -> d n",
			d=d_inner,
		).contiguous()
		A_log = torch.log(A)  # Keep A_log in fp32
		if copies > 1:
			A_log = repeat(A_log, "d n -> r d n", r=copies)
			if merge:
				A_log = A_log.flatten(0, 1)
		A_log = nn.Parameter(A_log)
		A_log._no_weight_decay = True
		return A_log

	@staticmethod
	def D_init(d_inner, copies=1, device=None, merge=True):
		# D "skip" parameter
		D = torch.ones(d_inner, device=device)
		if copies > 1:
			D = repeat(D, "n1 -> r n1", r=copies)
			if merge:
				D = D.flatten(0, 1)
		D = nn.Parameter(D)  # Keep in fp32
		D._no_weight_decay = True
		return D

	def forward_corev0(self, x: torch.Tensor):
		self.selective_scan = selective_scan_fn

		B, C, H, W = x.shape
		L = H * W
		K = 4

		x_90 = torch.rot90(x, k=-1, dims=(2, 3))
		x_180 = torch.rot90(x, k=-2, dims=(2, 3))
		x_270 = torch.rot90(x, k=-3, dims=(2, 3))

		if H == W == 9:
			indices = torch.load('9_9_index.pt')
		elif H == W == 11:
			indices = torch.load('11_11_index.pt')
		else:
			print("generate other patchs indices")
		rows, cols = indices[0], indices[1]

		x1 = x[:, :, rows, cols]
		x2 = x_90[:, :, rows, cols]
		x3 = x_180[:, :, rows, cols]
		x4 = x_270[:, :, rows, cols]

		xs = torch.stack([x1, x2, x3, x4], dim=1)

		x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
		dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
		dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

		xs = xs.float().view(B, -1, L)  # (b, k * d, l)
		dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
		Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
		Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
		Ds = self.Ds.float().view(-1)  # (k * d)
		As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
		dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

		out_y = self.selective_scan(
			xs, dts,
			As, Bs, Cs, Ds, z=None,
			delta_bias=dt_projs_bias,
			delta_softplus=True,
			return_last_state=False,
		).view(B, K, -1, L)
		assert out_y.dtype == torch.float

		y1 = torch.zeros(B, C, H, W, dtype=torch.float32).cuda()
		y2 = torch.zeros(B, C, H, W, dtype=torch.float32).cuda()
		y3 = torch.zeros(B, C, H, W, dtype=torch.float32).cuda()
		y4 = torch.zeros(B, C, H, W, dtype=torch.float32).cuda()

		y1[:, :, rows, cols] = out_y[:, 0]

		y2[:, :, rows, cols] = out_y[:, 1]
		y2 = torch.rot90(y2, k=1, dims=(2, 3))

		y3[:, :, rows, cols] = out_y[:, 2]
		y3 = torch.rot90(y3, k=2, dims=(2, 3))

		y4[:, :, rows, cols] = out_y[:, 3]
		y4 = torch.rot90(y4, k=3, dims=(2, 3))

		return y1, y2, y3, y4

	def forward(self, x: torch.Tensor):
		xz = self.in_proj(x)
		x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)
		x = x.permute(0, 3, 1, 2).contiguous()
		x = self.act(self.conv2d(x))  # (b, d, h, w)

		y1, y2, y3, y4 = self.forward_core(x)

		assert y1.dtype == torch.float32
		y = self.gamma1 * y1 + self.gamma2 * y2  + self.gamma3 * y3 + self.gamma4 * y4
		y = y.permute(0, 2, 3, 1)
		y = self.out_norm(y)
		y = y * F.silu(z)
		out = self.out_proj(y)
		if self.dropout is not None:
			out = self.dropout(out)
		return out


class spatial_Mamba(nn.Module):
	def __init__(self, image_size, patch_size=1, in_chans=64, depths=[1], dims=96,
				 d_state=16, attn_drop_rate=0., drop_path_rate=0.1,
				 norm_layer=nn.LayerNorm, patch_norm=True, **kwargs):
		super().__init__()
		self.embed_dim = dims
		self.num_features = dims
		self.dims = dims
		self.ln_1 = norm_layer(dims)

		self.patch_embed = PatchEmbed2D_Single(image_size=image_size, patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
										norm_layer=norm_layer if patch_norm else None)

		self.ape = True
		if self.ape:
			self.absolute_pos_embed_1 = nn.Parameter(
				torch.zeros(1, self.patch_embed.grid_size[0], self.patch_embed.grid_size[1],  self.embed_dim)
			)
			trunc_normal_(self.absolute_pos_embed_1, std=.02)
			self.pixel_pos_embedding_relative = nn.Parameter(
				torch.zeros(1, self.patch_embed.grid_size[0] * self.patch_embed.grid_size[1], self.embed_dim)
			)
			trunc_normal_(self.pixel_pos_embedding_relative, std=.02)
		self.pos_drop = nn.Dropout(p=0.01)

		dpr = torch.linspace(0, drop_path_rate, sum(depths))
		self.drop_path = DropPath(dpr)

		self.fdcss_mamba = FDCSS_Mamba(d_model=dims, dropout=attn_drop_rate, d_state=d_state, **kwargs)

		self.conv = nn.Conv2d(self.embed_dim, in_chans,1,1)

		self.apply(self._init_weights)
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

	def _init_weights(self, m: nn.Module):
		if isinstance(m, nn.Linear):
			trunc_normal_(m.weight, std=.02)
			if isinstance(m, nn.Linear) and m.bias is not None:
				nn.init.constant_(m.bias, 0)
		elif isinstance(m, nn.LayerNorm):
			nn.init.constant_(m.bias, 0)
			nn.init.constant_(m.weight, 1.0)

	@torch.jit.ignore
	def no_weight_decay(self):
		return {'absolute_pos_embed'}

	@torch.jit.ignore
	def no_weight_decay_keywords(self):
		return {'relative_position_bias_table'}

	def get_position_embedding(self, x, center_index, cls_token=False):
		center_h, center_w = center_index
		b, h, w, c = x.shape
		pos_index = []
		for i in range(h):
			temp_index = []
			for j in range(w):
				temp_index.append(max(abs(i - center_h), abs(j - center_w)))
			pos_index.append(temp_index[:])
		pos_index = np.asarray(pos_index)
		pos_index = pos_index.reshape(-1)
		if cls_token:
			pos_index = np.asarray([-1] + list(pos_index))
		pos_emb = self.pixel_pos_embedding_relative[:, pos_index, :]
		pos_emb = pos_emb.view(1, h, w, c)
		return pos_emb

	def forward(self, x):
		x = self.patch_embed(x)
		b, h, w, c = x.shape
		if self.ape:
			pos_emb = self.get_position_embedding(x, (h // 2, w // 2))
			x = x + self.absolute_pos_embed_1 + pos_emb
		x = self.pos_drop(x)

		x = self.ln_1(x)
		x = self.fdcss_mamba(x)
		x = self.drop_path(x)

		x = x.permute(0, 3, 1, 2)
		x = self.conv(x)

		return x


class PatchEmbed2D_Single(nn.Module):
	def __init__(self, image_size, patch_size=1, in_chans=64, embed_dim=96, norm_layer=None):
		super().__init__()
		if isinstance(patch_size, int):
			patch_size = (patch_size, patch_size)
		if isinstance(image_size, int):
			image_size = (image_size, image_size)
		self.stride = patch_size[0]
		self.grid_size = ((image_size[0] - patch_size[0]) // self.stride + 1, (image_size[1] - patch_size[1]) // self.stride + 1)
		self.proj1 = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
		if norm_layer is not None:
			self.norm1 = norm_layer(embed_dim)
		else:
			self.norm1 = None

	def forward(self, x):
		x = self.proj1(x).permute(0, 2, 3, 1)
		if self.norm1 is not None:
			x = self.norm1(x)

		return x


class PatchEmbed2D(nn.Module):
	def __init__(self, image_size, patch_size=1, in_chans=64, embed_dim=96, norm_layer=None, **kwargs):
		super().__init__()
		if isinstance(patch_size, int):
			patch_size = (patch_size, patch_size)
		if isinstance(image_size, int):
			image_size = (image_size, image_size)
		self.stride = patch_size[0]
		self.grid_size = ((image_size[0] - patch_size[0]) // self.stride + 1, (image_size[1] - patch_size[1]) // self.stride + 1)
		self.proj1 = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
		if norm_layer is not None:
			self.norm1 = norm_layer(embed_dim)
		else:
			self.norm1 = None

	def forward(self, x1, x2, x3):
		x1 = self.proj1(x1).permute(0, 2, 3, 1)
		x2 = self.proj1(x2).permute(0, 2, 3, 1)
		x3 = self.proj1(x3).permute(0, 2, 3, 1)
		if self.norm1 is not None:
			x1 = self.norm1(x1)
			x2 = self.norm1(x2)
			x3 = self.norm1(x3)
		return x1, x2, x3


class PatchMerging2D(nn.Module):
	def __init__(self, dim, norm_layer=nn.LayerNorm):
		super().__init__()
		self.dim = dim
		self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
		self.norm = norm_layer(4 * dim)

	def forward(self, x):
		B, H, W, C = x.shape

		SHAPE_FIX = [-1, -1]
		if (W % 2 != 0) or (H % 2 != 0):
			print(f"Warning, x.shape {x.shape} is not match even ===========", flush=True)
			SHAPE_FIX[0] = H // 2
			SHAPE_FIX[1] = W // 2

		x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
		x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
		x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
		x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C

		if SHAPE_FIX[0] > 0:
			x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
			x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
			x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
			x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]

		x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
		x = x.view(B, H // 2, W // 2, 4 * C)  # B H/2*W/2 4*C

		x = self.norm(x)
		x = self.reduction(x)

		return x


class SS2D(nn.Module):
	def __init__(
			self,
			height,
			width,
			d_model,
			d_state=16,
			d_conv=3,
			expand=2,
			dt_rank="auto",
			dt_min=0.001,
			dt_max=0.1,
			dt_init="random",
			dt_scale=1.0,
			dt_init_floor=1e-4,
			dropout=0.,
			conv_bias=True,
			bias=False,
			device=None,
			dtype=None,
			**kwargs,
	):
		factory_kwargs = {"device": device, "dtype": dtype}
		super().__init__()
		self.patch_size = height * width
		self.d_model = d_model
		self.d_state = d_state
		self.d_conv = d_conv
		self.expand = expand
		self.d_inner = int(self.expand * self.d_model)
		self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

		self.in_proj1 = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
		self.in_proj2 = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
		self.in_proj3 = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
		self.conv2d1 = nn.Conv2d(
			in_channels=self.d_inner,
			out_channels=self.d_inner,
			groups=self.d_inner,
			bias=conv_bias,
			kernel_size=d_conv,
			padding=(d_conv - 1) // 2,
			**factory_kwargs,
		)
		self.conv2d2 = nn.Conv2d(
			in_channels=self.d_inner,
			out_channels=self.d_inner,
			groups=self.d_inner,
			bias=conv_bias,
			kernel_size=d_conv,
			padding=(d_conv - 1) // 2,
			**factory_kwargs,
		)
		self.conv2d3 = nn.Conv2d(
			in_channels=self.d_inner,
			out_channels=self.d_inner,
			groups=self.d_inner,
			bias=conv_bias,
			kernel_size=d_conv,
			padding=(d_conv - 1) // 2,
			**factory_kwargs,
		)
		self.act = nn.SiLU()

		self.x_proj = tuple(
			nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
			for _ in range(self.patch_size)
		)
		self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
		del self.x_proj

		self.dt_projs = tuple(
			self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
			for _ in range(self.patch_size)
		)
		self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
		self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
		del self.dt_projs

		self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=self.patch_size, merge=True)
		self.Ds = self.D_init(self.d_inner, copies=self.patch_size, merge=True)

		self.forward_core = self.forward_corev0

		self.out_norm1 = nn.LayerNorm(self.d_inner)
		self.out_norm2 = nn.LayerNorm(self.d_inner)
		self.out_norm3 = nn.LayerNorm(self.d_inner)
		self.out_proj1 = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
		self.out_proj2 = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
		self.out_proj3 = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
		self.dropout = nn.Dropout(dropout) if dropout > 0. else None

	@staticmethod
	def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
				**factory_kwargs):
		dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

		# Initialize special dt projection to preserve variance at initialization
		dt_init_std = dt_rank ** -0.5 * dt_scale
		if dt_init == "constant":
			nn.init.constant_(dt_proj.weight, dt_init_std)
		elif dt_init == "random":
			nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
		else:
			raise NotImplementedError

		# Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
		dt = torch.exp(
			torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
		).clamp(min=dt_init_floor)
		# Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
		inv_dt = dt + torch.log(-torch.expm1(-dt))
		with torch.no_grad():
			dt_proj.bias.copy_(inv_dt)
		# Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
		dt_proj.bias._no_reinit = True

		return dt_proj

	@staticmethod
	def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
		# S4D real initialization
		A = repeat(
			torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
			"n -> d n",
			d=d_inner,
		).contiguous()
		A_log = torch.log(A)  # Keep A_log in fp32
		if copies > 1:
			A_log = repeat(A_log, "d n -> r d n", r=copies)
			if merge:
				A_log = A_log.flatten(0, 1)
		A_log = nn.Parameter(A_log)
		A_log._no_weight_decay = True
		return A_log

	@staticmethod
	def D_init(d_inner, copies=1, device=None, merge=True):
		# D "skip" parameter
		D = torch.ones(d_inner, device=device)
		if copies > 1:
			D = repeat(D, "n1 -> r n1", r=copies)
			if merge:
				D = D.flatten(0, 1)
		D = nn.Parameter(D)  # Keep in fp32
		D._no_weight_decay = True
		return D

	def forward_corev0(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor):
		self.selective_scan = selective_scan_fn

		B1, C1, H1, W1 = x1.shape
		B2, C2, H2, W2 = x2.shape
		B3, C3, H3, W3 = x3.shape

		assert B1 == B2 == B3 and C1 == C2 == C3 and H1 == H2 == H3 and W1 == W2 == W3

		B, C, H, W = B1, C1, H1, W1
		L = 3
		K = H * W

		x1 = x1.view(B, C, H*W)
		x2 = x2.view(B, C, H*W)
		x3 = x3.view(B, C, H*W)
		t1 = [x1, x2, x3]

		xs = torch.stack(t1, dim=3).permute(0, 2, 1, 3).contiguous().cuda()

		x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
		dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
		dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

		xs = xs.float().view(B, -1, L)  # (b, k * d, l)
		dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
		Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
		Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
		Ds = self.Ds.float().view(-1)  # (k * d)
		As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
		dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

		out_y = self.selective_scan(
			xs, dts,
			As, Bs, Cs, Ds, z=None,
			delta_bias=dt_projs_bias,
			delta_softplus=True,
			return_last_state=False,
		).view(B, K, -1, L)
		assert out_y.dtype == torch.float

		final_result = [out_y[:, :, :, i].permute(0, 2, 1).view(B, -1, H, W) for i in range(L)]

		return final_result

	def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor):
		xz1 = self.in_proj1(x1)
		x1, z1 = xz1.chunk(2, dim=-1) # (b, h, w, d)

		xz2 = self.in_proj2(x2)
		x2, z2 = xz2.chunk(2, dim=-1)

		xz3 = self.in_proj3(x3)
		x3, z3 = xz3.chunk(2, dim=-1)

		x1 = x1.permute(0, 3, 1, 2).contiguous()
		x1 = self.act(self.conv2d1(x1)) # (b, d, h, w)
		x2 = x2.permute(0, 3, 1, 2).contiguous()
		x2 = self.act(self.conv2d2(x2))  # (b, d, h, w)
		x3 = x3.permute(0, 3, 1, 2).contiguous()
		x3 = self.act(self.conv2d3(x3))  # (b, d, h, w)

		y = self.forward_core(x1, x2, x3)

		assert y[0].dtype == torch.float32
		y1 = y[0].permute(0, 2, 3, 1).contiguous().cuda()
		y2 = y[1].permute(0, 2, 3, 1).contiguous().cuda()
		y3 = y[2].permute(0, 2, 3, 1).contiguous().cuda()
		y1, y2, y3 = self.out_norm1(y1), self.out_norm2(y2), self.out_norm3(y3)
		y1 = y1 * F.silu(z1)
		y2 = y2 * F.silu(z2)
		y3 = y3 * F.silu(z3)
		out1, out2, out3 = self.out_proj1(y1), self.out_proj2(y2), self.out_proj3(y3)
		if self.dropout is not None:
			out1, out2, out3 = self.dropout(out1), self.dropout(out2), self.dropout(out3)
		return out1, out2, out3


class SS_Conv_SSM(nn.Module):
	def __init__(
		self,
		height,
		width,
		hidden_dim: int = 0,
		drop_path: float = 0,
		norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
		attn_drop_rate: float = 0,
		d_state: int = 16,
		**kwargs,
	):
		super().__init__()
		self.ln_1 = norm_layer(hidden_dim)
		self.ln_2 = norm_layer(hidden_dim)
		self.ln_3 = norm_layer(hidden_dim)
		self.self_attention = SS2D(height=height, width=width, d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)

		self.drop_path = DropPath(drop_path)

	def forward(self, x1, x2, x3):
		x1_res, x2_res, x3_res = x1, x2, x3
		x1 = self.ln_1(x1)
		x2 = self.ln_2(x2)
		x3 = self.ln_3(x3)

		x1, x2, x3 = self.self_attention(x1, x2, x3)
		x1, x2, x3 = self.drop_path(x1), self.drop_path(x2), self.drop_path(x3)
		x1 = x1 + x1_res
		x2 = x2 + x2_res
		x3 = x3 + x3_res

		x = x1 + x2 + x3

		return x

class VSSLayer(nn.Module):
	def __init__(
			self,
			height,
			width,
			dim,
			depth,
			attn_drop=0.,
			drop_path=0.,
			norm_layer=nn.LayerNorm,
			downsample=None,
			use_checkpoint=False,
			d_state=16,
			**kwargs,
	):
		super().__init__()
		self.dim = dim
		self.use_checkpoint = use_checkpoint

		self.blocks = nn.ModuleList([
			SS_Conv_SSM(
				height=height,
				width=width,
				hidden_dim=dim,
				drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
				norm_layer=norm_layer,
				attn_drop_rate=attn_drop,
				d_state=d_state,
			)
			for i in range(depth)])

		if True:
			def _init_weights(module: nn.Module):
				for name, p in module.named_parameters():
					if name in ["out_proj.weight"]:
						p = p.clone().detach_()
						nn.init.kaiming_uniform_(p, a=math.sqrt(5))

			self.apply(_init_weights)

		if downsample is not None:
			self.downsample = downsample(dim=dim, norm_layer=norm_layer)
		else:
			self.downsample = None

	def forward(self, x1, x2, x3):
		for blk in self.blocks:
			if self.use_checkpoint:
				x = checkpoint.checkpoint(blk, x)
			else:
				x = blk(x1, x2, x3)

		if self.downsample is not None:
			x = self.downsample(x)

		return x



class Mamba_Fusion(nn.Module):
	def __init__(self, image_size, patch_size=1, in_chans=64, num_classes=1000, depths=[1], dims=[96],
				 d_state=16, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
				 norm_layer=nn.LayerNorm, patch_norm=True,
				 use_checkpoint=False, **kwargs):
		super().__init__()
		self.num_classes = num_classes
		self.num_layers = len(depths)
		if isinstance(dims, int):
			dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
		self.embed_dim = dims[0]
		self.num_features = dims[-1]
		self.dims = dims

		self.patch_embed = PatchEmbed2D(image_size=image_size, patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
										norm_layer=norm_layer if patch_norm else None)

		self.ape = True
		if self.ape:
			self.absolute_pos_embed_1 = nn.Parameter(
				torch.zeros(1, self.patch_embed.grid_size[0], self.patch_embed.grid_size[1],  self.embed_dim)
			)
			trunc_normal_(self.absolute_pos_embed_1, std=.02)
		self.pos_drop = nn.Dropout(p=drop_rate)

		dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

		self.layers = nn.ModuleList()
		for i_layer in range(self.num_layers):
			layer = VSSLayer(
				height=self.patch_embed.grid_size[0],
				width=self.patch_embed.grid_size[1],
				dim=dims[i_layer],
				depth=depths[i_layer],
				d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
				drop=drop_rate,
				attn_drop=attn_drop_rate,
				drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
				norm_layer=norm_layer,
				downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
				use_checkpoint=use_checkpoint,
			)
			self.layers.append(layer)

		self.conv = nn.Conv2d(self.embed_dim, in_chans,1,1)

		self.apply(self._init_weights)
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

	def _init_weights(self, m: nn.Module):
		if isinstance(m, nn.Linear):
			trunc_normal_(m.weight, std=.02)
			if isinstance(m, nn.Linear) and m.bias is not None:
				nn.init.constant_(m.bias, 0)
		elif isinstance(m, nn.LayerNorm):
			nn.init.constant_(m.bias, 0)
			nn.init.constant_(m.weight, 1.0)

	@torch.jit.ignore
	def no_weight_decay(self):
		return {'absolute_pos_embed'}

	@torch.jit.ignore
	def no_weight_decay_keywords(self):
		return {'relative_position_bias_table'}

	def forward_backbone(self, x1, x2, x3):
		x1, x2, x3 = self.patch_embed(x1, x2, x3)
		if self.ape:
			x1 = x1 + self.absolute_pos_embed_1
			x2 = x2 + self.absolute_pos_embed_1
			x3 = x3 + self.absolute_pos_embed_1
		x1 = self.pos_drop(x1)
		x2 = self.pos_drop(x2)
		x3 = self.pos_drop(x3)

		for layer in self.layers:
			x = layer(x1, x2, x3)
		return x

	def forward(self, x1, x2, x3):
		x = self.forward_backbone(x1, x2, x3)
		x = x.permute(0, 3, 1, 2)
		x = self.conv(x)

		return x


class MambaLayer_c(nn.Module):
	def __init__(self, channel, dim=256, d_state=16, d_conv=4, expand=2):
		super().__init__()
		self.channel = channel
		self.gap = nn.AdaptiveAvgPool2d(1)
		self.conv2d = nn.Conv2d(1, dim, 1, 1, 0)
		self.conv2d1 = nn.Conv2d(channel, 64, 1, 1, 0)

		self.mamba1 = Mamba(
			d_model=dim,  # Model dimension d_model
			d_state=d_state,  # SSM state expansion factor
			d_conv=d_conv,  # Local convolution width
			expand=expand # Block expansion factor
		)

	def forward(self, x_band): # B, C, H, W
		x_band = self.gap(x_band)
		x_band = x_band.squeeze()
		x_band = x_band.unsqueeze(1).unsqueeze(2)
		x_band = self.conv2d(x_band)
		x_band = x_band.squeeze()
		b, d, c = x_band.shape
		pos_embed = nn.Parameter(torch.zeros(1, d, c)).cuda()
		trunc_normal_(pos_embed, std=.02)
		x_band = x_band + pos_embed
		x_band_flip = x_band.flip(dims=[2])

		x_band = x_band.permute(0, 2, 1)
		x_band_flip = x_band_flip.permute(0, 2, 1)
		x_band = self.mamba1(x_band)
		x_band_flip = self.mamba1(x_band_flip)
		x_band = x_band + x_band_flip

		x_band = torch.mean(x_band, dim=2).unsqueeze(2).unsqueeze(3)
		x_band = self.conv2d1(x_band)

		return x_band


class CNN_Encoder(nn.Module):
	def __init__(self, image_size, band1, band2, band3):
		super(CNN_Encoder, self).__init__()
		self.conv11 = nn.Sequential(
			nn.Conv2d(band1, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
		)
		self.conv12 = nn.Sequential(
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
		)
		self.conv13 = nn.Sequential(
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
			nn.Dropout(0.5),
		)

		self.conv21 = nn.Sequential(
			nn.Conv2d(band2, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
		)
		self.conv22 = nn.Sequential(
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
		)
		self.conv23 = nn.Sequential(
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
			nn.Dropout(0.5),
		)

		self.conv31 = nn.Sequential(
			nn.Conv2d(band3, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
		)
		self.conv32 = nn.Sequential(
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
		)
		self.conv33 = nn.Sequential(
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(),
			nn.Dropout(0.5),
		)

		self.mamba11 = MambaLayer_c(channel=band1, dim=128, d_state=16, d_conv=4, expand=2)
		self.s_m1 = spatial_Mamba(image_size=image_size, patch_size=1, in_chans=band2, depths=[1], dims=128, d_state=16)
		self.s_m2 = spatial_Mamba(image_size=image_size, patch_size=1, in_chans=band2, depths=[1], dims=128, d_state=16)

		self.gamma1 = torch.nn.Parameter(torch.Tensor([1.0]))
		self.gamma2 = torch.nn.Parameter(torch.Tensor([1.0]))
		self.gamma3 = torch.nn.Parameter(torch.Tensor([1.0]))
		self.gamma4 = torch.nn.Parameter(torch.Tensor([1.0]))


	def forward(self, x1, x2, x3):
		x_band = x1

		x_band = self.mamba11(x_band)

		x2_g = self.s_m1(x2)
		x2_g = self.s_m2(x2_g)

		x2 = self.gamma3 * x2 + self.gamma4 * x2_g

		x1 = self.conv11(x1)
		x2 = self.conv21(x2)
		x3 = self.conv31(x3)

		x1 = self.conv12(x1)
		x2 = self.conv22(x2)
		x3 = self.conv32(x3)

		x1 = self.conv13(x1)
		x2 = self.conv23(x2)
		x3 = self.conv33(x3)

		x2 = self.gamma1 * x2 + self.gamma2 * x_band

		return x1, x2, x3


class CNN_Classifier(nn.Module):
	def __init__(self, Classes):
		super(CNN_Classifier, self).__init__()
		self.conv1 = nn.Sequential(
			nn.Conv2d(64, 32, 1),
			nn.BatchNorm2d(32),
			nn.LeakyReLU(),
			nn.AdaptiveAvgPool2d(1),
		)
		self.conv2 = nn.Sequential(
			nn.Conv2d(32, Classes, 1),
		)

	def forward(self, x):
		x = self.conv1(x)
		x = self.conv2(x)
		x = x.view(x.size(0), -1)

		return x


class MambaTri(nn.Module):
	def __init__(self, image_size, band1, band2, band3, num_classes):
		super().__init__()
		self.cnn_encoder = CNN_Encoder(image_size, band1, band2, band3)
		self.mamba_fusion = Mamba_Fusion(image_size=image_size, patch_size=1, in_chans=64, num_classes=num_classes,
										 depths=[1], dims=[96], d_state=16)

		self.cnn_classifier = CNN_Classifier(num_classes)

	def forward(self, data1, data2, data3):
		data1 = data1.permute(0, 3, 1, 2)
		data2 = data2.permute(0, 3, 1, 2)
		data3 = data3.permute(0, 3, 1, 2)

		out1, out2, out3 = self.cnn_encoder(data1, data2, data3)
		add = self.mamba_fusion(out1, out2, out3)

		pred_1 = self.cnn_classifier(add)

		return pred_1
