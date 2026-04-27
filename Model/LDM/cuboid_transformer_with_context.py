"""
Cuboid Transformer với Optional Context Cross-Attention
========================================================

File này mở rộng cuboid_transformer.py với khả năng thêm cross-attention 
để kết hợp thông tin khí tượng (hoặc context khác) được encode thành vector.

Điểm khác biệt chính:
- CuboidSelfAttentionLayer có thêm tham số `use_context_cross_attn` và `context_dim`
- Khi `use_context_cross_attn=True`, sau self-attention, model sẽ thực hiện 
  cross-attention với context embeddings (VD: thông tin khí tượng)
  
Ví dụ sử dụng:
```python
# Encode thông tin khí tượng thành vector
weather_encoder = nn.Linear(weather_features_dim, context_dim)
weather_context = weather_encoder(weather_data)  # (B, num_tokens, context_dim)

# Tạo attention layer với context cross-attention
attn_layer = CuboidSelfAttentionLayer(
    dim=256,
    num_heads=8,
    use_context_cross_attn=True,  # Bật cross-attention với context
    context_dim=512,  # Dimension của weather context
)

# Forward pass
output = attn_layer(x, global_vectors=None, context=weather_context)
```

Author: Modified from original cuboid_transformer.py
Date: December 2025
"""

from typing import Sequence, Union, Optional
import warnings
from functools import lru_cache
from collections import OrderedDict
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange

# Import từ file gốc
from .cuboid_transformer import (
    PosEmbed, PositionwiseFFN, PatchMerging3D, Upsample3DLayer,
    cuboid_reorder, cuboid_reorder_reverse,
    compute_cuboid_self_attention_mask, masked_softmax, update_cuboid_size_shift_size
)
from .cuboid_transformer_patterns import CuboidSelfAttentionPatterns, CuboidCrossAttentionPatterns
from .utils import (
    get_activation, get_norm_layer,
    _generalize_padding, _generalize_unpadding,
    apply_initialization, round_to, WrapIdentity
)


class CuboidSelfAttentionWithContext(nn.Module):
    """
    Cuboid Self-Attention Layer với Optional Context Cross-Attention
    
    Mở rộng CuboidSelfAttentionLayer với khả năng kết hợp thông tin từ 
    context embeddings (VD: thông tin khí tượng, điều kiện môi trường, etc.)
    
    Luồng xử lý:
    1. Self-Attention giữa các cuboids (như bình thường)
    2. [OPTIONAL] Cross-Attention với context embeddings
    3. Kết hợp kết quả
    
    Parameters
    ----------
    use_context_cross_attn : bool
        Bật/tắt cross-attention với context. Nếu False, hoạt động như self-attention thông thường
    context_dim : int
        Dimension của context embeddings. Nếu None, mặc định bằng `dim`
    context_num_heads : int
        Số attention heads cho cross-attention. Nếu None, dùng cùng với `num_heads`
    """
    def __init__(self,
                 dim,
                 num_heads,
                 cuboid_size=(2, 7, 7),
                 shift_size=(0, 0, 0),
                 strategy=('l', 'l', 'l'),
                 padding_type='ignore',
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 use_final_proj=True,
                 norm_layer='layer_norm',
                 use_global_vector=False,
                 use_global_self_attn=False,
                 separate_global_qkv=False,
                 global_dim_ratio=1,
                 checkpoint_level=True,
                 use_relative_pos=True,
                 # New parameters for context cross-attention
                 use_context_cross_attn=False,
                 context_dim=None,
                 context_num_heads=None,
                 # Initialization
                 attn_linear_init_mode="0",
                 ffn_linear_init_mode="2",
                 norm_init_mode="0",
                 ):
        super(CuboidSelfAttentionWithContext, self).__init__()
        
        # Initialization modes
        self.attn_linear_init_mode = attn_linear_init_mode
        self.ffn_linear_init_mode = ffn_linear_init_mode
        self.norm_init_mode = norm_init_mode

        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.dim = dim
        self.cuboid_size = cuboid_size
        self.shift_size = shift_size
        self.strategy = strategy
        self.padding_type = padding_type
        self.use_final_proj = use_final_proj
        self.use_relative_pos = use_relative_pos
        
        # Global vectors (giống original)
        self.use_global_vector = use_global_vector
        self.use_global_self_attn = use_global_self_attn
        self.separate_global_qkv = separate_global_qkv
        if global_dim_ratio != 1:
            assert separate_global_qkv == True, \
                f"Setting global_dim_ratio != 1 requires separate_global_qkv == True."
        self.global_dim_ratio = global_dim_ratio
        
        # Context cross-attention (MỚI)
        self.use_context_cross_attn = use_context_cross_attn
        self.context_dim = context_dim if context_dim is not None else dim
        self.context_num_heads = context_num_heads if context_num_heads is not None else num_heads
        assert dim % self.context_num_heads == 0, "dim must be divisible by context_num_heads"

        assert self.padding_type in ['ignore', 'zeros', 'nearest']
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Relative position bias cho self-attention
        if use_relative_pos:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * cuboid_size[0] - 1) * (2 * cuboid_size[1] - 1) * (2 * cuboid_size[2] - 1), num_heads))
            nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

            coords_t = torch.arange(self.cuboid_size[0])
            coords_h = torch.arange(self.cuboid_size[1])
            coords_w = torch.arange(self.cuboid_size[2])
            coords = torch.stack(torch.meshgrid(coords_t, coords_h, coords_w))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.cuboid_size[0] - 1
            relative_coords[:, :, 1] += self.cuboid_size[1] - 1
            relative_coords[:, :, 2] += self.cuboid_size[2] - 1
            relative_coords[:, :, 0] *= (2 * self.cuboid_size[1] - 1) * (2 * self.cuboid_size[2] - 1)
            relative_coords[:, :, 1] *= (2 * self.cuboid_size[2] - 1)
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index)
        
        # Self-attention QKV (giống original)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)

        # Context cross-attention layers (MỚI - QUAN TRỌNG)
        if self.use_context_cross_attn:
            context_head_dim = dim // self.context_num_heads
            self.context_scale = qk_scale or context_head_dim ** -0.5
            
            # Query từ features (sau self-attention), Key & Value từ context
            self.context_q = nn.Linear(dim, dim, bias=qkv_bias)
            self.context_kv = nn.Linear(self.context_dim, dim * 2, bias=qkv_bias)
            self.context_attn_drop = nn.Dropout(attn_drop)
            
            # Norm riêng cho context
            self.context_norm = get_norm_layer(norm_layer, in_channels=self.context_dim)
            
            # Projection để kết hợp self-attn output + cross-attn output
            self.context_combine = nn.Linear(dim * 2, dim)

        # Final projection
        if use_final_proj:
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)
            if self.use_global_vector:
                self.global_proj = nn.Linear(
                    in_features=global_dim_ratio * dim,
                    out_features=global_dim_ratio * dim)

        # Normalization layers
        self.norm = get_norm_layer(norm_layer, in_channels=dim)
        if self.use_global_vector:
            self.global_vec_norm = get_norm_layer(norm_layer, in_channels=global_dim_ratio*dim)

        self.checkpoint_level = checkpoint_level
        self.reset_parameters()

    def reset_parameters(self):
        apply_initialization(self.qkv, linear_mode=self.attn_linear_init_mode)
        apply_initialization(self.norm, norm_mode=self.norm_init_mode)
        
        if self.use_final_proj:
            apply_initialization(self.proj, linear_mode=self.ffn_linear_init_mode)
        
        if self.use_global_vector:
            apply_initialization(self.global_vec_norm, norm_mode=self.norm_init_mode)
            if self.separate_global_qkv:
                apply_initialization(self.l2g_q_net, linear_mode=self.attn_linear_init_mode)
                apply_initialization(self.l2g_global_kv_net, linear_mode=self.attn_linear_init_mode)
                apply_initialization(self.g2l_global_q_net, linear_mode=self.attn_linear_init_mode)
                apply_initialization(self.g2l_k_net, linear_mode=self.attn_linear_init_mode)
                apply_initialization(self.g2l_v_net, linear_mode=self.attn_linear_init_mode)
                if self.use_global_self_attn:
                    apply_initialization(self.g2g_global_qkv_net, linear_mode=self.attn_linear_init_mode)
            else:
                apply_initialization(self.global_qkv, linear_mode=self.attn_linear_init_mode)
        
        if self.use_context_cross_attn:
            apply_initialization(self.context_q, linear_mode=self.attn_linear_init_mode)
            apply_initialization(self.context_kv, linear_mode=self.attn_linear_init_mode)
            apply_initialization(self.context_norm, norm_mode=self.norm_init_mode)
            apply_initialization(self.context_combine, linear_mode=self.ffn_linear_init_mode)

    def forward(self, x, global_vectors=None, context=None):
        """
        Parameters
        ----------
        x : Tensor
            Input features, shape (B, T, H, W, C)
        global_vectors : Tensor, optional
            Global memory vectors, shape (B, num_global, global_dim_ratio * dim)
        context : Tensor, optional
            Context embeddings (VD: weather info), shape (B, num_context_tokens, context_dim)
            Chỉ cần khi use_context_cross_attn=True
            
        Returns
        -------
        output : Tensor hoặc tuple
            Nếu use_global_vector=False: trả về x (B, T, H, W, C)
            Nếu use_global_vector=True: trả về (x, new_global_vectors)
        """
        # BƯỚC 1: Self-Attention (giống original CuboidSelfAttentionLayer)
        x_self_attn, new_global_vectors = self._self_attention(x, global_vectors)
        
        # BƯỚC 2: Context Cross-Attention (MỚI - TÙY CHỌN)
        if self.use_context_cross_attn and context is not None:
            x_cross_attn = self._context_cross_attention(x_self_attn, context)
            # Kết hợp self-attn và cross-attn
            x = self.context_combine(torch.cat([x_self_attn, x_cross_attn], dim=-1))
        else:
            x = x_self_attn
        
        return x

    def _self_attention(self, x, global_vectors=None):
        """Self-Attention bên trong cuboids (code gốc từ CuboidSelfAttentionLayer)"""
        x = self.norm(x)
        B, T, H, W, C_in = x.shape
        assert C_in == self.dim
        

        cuboid_size, shift_size = update_cuboid_size_shift_size(
            (T, H, W), self.cuboid_size, self.shift_size, self.strategy)
        
        # Padding
        pad_t = (cuboid_size[0] - T % cuboid_size[0]) % cuboid_size[0]
        pad_h = (cuboid_size[1] - H % cuboid_size[1]) % cuboid_size[1]
        pad_w = (cuboid_size[2] - W % cuboid_size[2]) % cuboid_size[2]
        x = _generalize_padding(x, pad_t, pad_h, pad_w, self.padding_type)

        # Shift window
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
        else:
            shifted_x = x
        
        # Reorder into cuboids
        reordered_x = cuboid_reorder(shifted_x, cuboid_size=cuboid_size, strategy=self.strategy)
        _, num_cuboids, cuboid_volume, _ = reordered_x.shape
        
        # Self-Attention
        attn_mask = compute_cuboid_self_attention_mask(
            (T, H, W), cuboid_size, shift_size=shift_size,
            strategy=self.strategy, padding_type=self.padding_type, device=x.device)
        
        head_C = C_in // self.num_heads
        qkv = self.qkv(reordered_x).reshape(B, num_cuboids, cuboid_volume, 3, self.num_heads, head_C)\
            .permute(3, 0, 4, 1, 2, 5)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn_score = q @ k.transpose(-2, -1)

        if self.use_relative_pos:
            relative_position_bias = self.relative_position_bias_table[
                self.relative_position_index[:cuboid_volume, :cuboid_volume].reshape(-1)]\
                .reshape(cuboid_volume, cuboid_volume, -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(1)
            attn_score = attn_score + relative_position_bias

        attn_score = masked_softmax(attn_score, mask=attn_mask)
        attn_score = self.attn_drop(attn_score)
        reordered_x = (attn_score @ v).permute(0, 2, 3, 1, 4).reshape(B, num_cuboids, cuboid_volume, self.dim)
        new_global_vector = None

        if self.use_final_proj:
            reordered_x = self.proj_drop(self.proj(reordered_x))
            if self.use_global_vector:
                new_global_vector = self.proj_drop(self.global_proj(new_global_vector))
        
        # Reverse: cuboid -> original shape
        shifted_x = cuboid_reorder_reverse(reordered_x, cuboid_size=cuboid_size, strategy=self.strategy,
                                           orig_data_shape=(T + pad_t, H + pad_h, W + pad_w))
        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x
        x = _generalize_unpadding(x, pad_t=pad_t, pad_h=pad_h, pad_w=pad_w, padding_type=self.padding_type)
        
        return x, new_global_vector

    def _context_cross_attention(self, x, context):
        """
        Cross-Attention giữa spatiotemporal features (x) và context embeddings
        
        Parameters
        ----------
        x : Tensor
            Features sau self-attention, shape (B, T, H, W, C)
        context : Tensor
            Context embeddings (VD: weather info), shape (B, num_tokens, context_dim)
            
        Returns
        -------
        output : Tensor
            Cross-attended features, shape (B, T, H, W, C)
        """
        B, T, H, W, C = x.shape
        _, num_tokens, context_C = context.shape
        
        # Normalize context
        context = self.context_norm(context)  # (B, num_tokens, context_dim)
        
        # Flatten spatial dimensions: (B, T, H, W, C) -> (B, T*H*W, C)
        x_flat = x.reshape(B, T * H * W, C)
        
        # Query từ x, Key & Value từ context
        head_C = C // self.context_num_heads
        
        q = self.context_q(x_flat).reshape(B, T * H * W, self.context_num_heads, head_C)\
            .permute(0, 2, 1, 3)  # (B, num_heads, T*H*W, head_C)
        q = q * self.context_scale
        
        kv = self.context_kv(context).reshape(B, num_tokens, 2, self.context_num_heads, head_C)\
            .permute(2, 0, 3, 1, 4)  # (2, B, num_heads, num_tokens, head_C)
        k, v = kv[0], kv[1]
        
        # Attention: (B, num_heads, T*H*W, num_tokens)
        attn_score = q @ k.transpose(-2, -1)
        attn_score = torch.softmax(attn_score, dim=-1)
        attn_score = self.context_attn_drop(attn_score)
        
        # Weighted sum: (B, num_heads, T*H*W, head_C)
        out = attn_score @ v
        
        # Reshape back: (B, num_heads, T*H*W, head_C) -> (B, T, H, W, C)
        out = out.permute(0, 2, 1, 3).reshape(B, T * H * W, C)
        out = out.reshape(B, T, H, W, C)
        
        return out


class StackCuboidSelfAttentionWithContext(nn.Module):
    """
    Stack nhiều lớp CuboidSelfAttentionWithContext
    
    Tương tự StackCuboidSelfAttentionBlock nhưng hỗ trợ context cross-attention
    
    Ví dụ sử dụng:
    ```python
    # Encode thông tin khí tượng
    weather_features = ...  # (B, num_weather_features)
    weather_encoder = nn.Linear(num_weather_features, context_dim)
    weather_context = weather_encoder(weather_features)  # (B, 1, context_dim) hoặc (B, num_tokens, context_dim)
    
    # Tạo block
    attn_block = StackCuboidSelfAttentionWithContext(
        dim=256,
        num_heads=8,
        block_cuboid_size=[(4,4,4), (4,4,4)],
        block_shift_size=[(0,0,0), (2,2,2)],
        use_context_cross_attn=True,
        context_dim=512,
    )
    
    # Forward
    output = attn_block(x, global_vectors=None, context=weather_context)
    ```
    """
    def __init__(self,
                 dim,
                 num_heads,
                 block_cuboid_size=[(4, 4, 4), (4, 4, 4)],
                 block_shift_size=[(0, 0, 0), (2, 2, 2)],
                 block_strategy=[('d', 'd', 'd'), ('l', 'l', 'l')],
                 padding_type='ignore',
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 ffn_drop=0.0,
                 activation='leaky',
                 gated_ffn=False,
                 norm_layer='layer_norm',
                 use_inter_ffn=False,
                 use_global_vector=False,
                 use_global_vector_ffn=True,
                 use_global_self_attn=False,
                 separate_global_qkv=False,
                 global_dim_ratio=1,
                 checkpoint_level=True,
                 use_relative_pos=True,
                 use_final_proj=True,
                 # Context cross-attention parameters
                 use_context_cross_attn=False,
                 context_dim=None,
                 context_num_heads=None,
                 # Initialization
                 attn_linear_init_mode="0",
                 ffn_linear_init_mode="0",
                 ffn2_linear_init_mode="2",
                 attn_proj_linear_init_mode="2",
                 norm_init_mode="0",
                 ):
        super(StackCuboidSelfAttentionWithContext, self).__init__()
        
        assert len(block_cuboid_size) == len(block_shift_size) == len(block_strategy)
        self.num_attn = len(block_cuboid_size)
        self.checkpoint_level = checkpoint_level
        self.use_inter_ffn = use_inter_ffn
        self.use_global_vector = use_global_vector
        self.use_global_vector_ffn = use_global_vector_ffn
        self.use_context_cross_attn = use_context_cross_attn

        # Create attention layers with context support
        self.attn_l = nn.ModuleList([
            CuboidSelfAttentionWithContext(
                dim=dim,
                num_heads=num_heads,
                cuboid_size=block_cuboid_size[i],
                shift_size=block_shift_size[i],
                strategy=block_strategy[i],
                padding_type=padding_type,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                use_final_proj=use_final_proj,
                norm_layer=norm_layer,
                use_global_vector=use_global_vector,
                use_global_self_attn=use_global_self_attn,
                separate_global_qkv=separate_global_qkv,
                global_dim_ratio=global_dim_ratio,
                checkpoint_level=False,  # Handle checkpointing at block level
                use_relative_pos=use_relative_pos,
                use_context_cross_attn=use_context_cross_attn,
                context_dim=context_dim,
                context_num_heads=context_num_heads,
                attn_linear_init_mode=attn_linear_init_mode,
                ffn_linear_init_mode=attn_proj_linear_init_mode,
                norm_init_mode=norm_init_mode,
            )
            for i in range(self.num_attn)
        ])

        # FFN layers (same as original)
        if use_inter_ffn:
            self.ffn_l = nn.ModuleList([
                PositionwiseFFN(
                    units=dim,
                    hidden_size=4 * dim,
                    activation_dropout=ffn_drop,
                    dropout=ffn_drop,
                    gated_proj=gated_ffn,
                    activation=activation,
                    normalization=norm_layer,
                    pre_norm=True,
                    linear_init_mode=ffn_linear_init_mode,
                    ffn2_linear_init_mode=ffn2_linear_init_mode,
                    norm_init_mode=norm_init_mode,
                )
                for _ in range(self.num_attn)
            ])
        else:
            self.ffn_l = nn.ModuleList([
                PositionwiseFFN(
                    units=dim,
                    hidden_size=4 * dim,
                    activation_dropout=ffn_drop,
                    dropout=ffn_drop,
                    gated_proj=gated_ffn,
                    activation=activation,
                    normalization=norm_layer,
                    pre_norm=True,
                    linear_init_mode=ffn_linear_init_mode,
                    ffn2_linear_init_mode=ffn2_linear_init_mode,
                    norm_init_mode=norm_init_mode,
                )
            ])

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.children():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()

    def forward(self, x, context=None):
        """
        Parameters
        ----------
        x : Tensor
            Input features (B, T, H, W, C)
        global_vectors : Tensor, optional
            Global memory vectors
        context : Tensor, optional
            Context embeddings (B, num_tokens, context_dim)
            Chỉ cần khi use_context_cross_attn=True
            
        Returns
        -------
        output : Tensor hoặc tuple
        """
        if self.use_inter_ffn:
            for idx, (attn, ffn) in enumerate(zip(self.attn_l, self.ffn_l)):
                if self.checkpoint_level >= 2 and self.training:
                    x = x + checkpoint.checkpoint(attn, x, None, context)
                else:
                    x = x + attn(x, None, context)
                if self.checkpoint_level >= 1 and self.training:
                    x = checkpoint.checkpoint(ffn, x)
                else:
                    x = ffn(x)
            return x
        else:
            
            for idx, attn in enumerate(self.attn_l):
                if self.checkpoint_level >= 2 and self.training:
                    out = checkpoint.checkpoint(attn, x, None, context)
                else:
                    out = attn(x, None, context)
                x = x + out
            if self.checkpoint_level >= 1 and self.training:
                x = checkpoint.checkpoint(self.ffn_l[0], x)
            else:
                x = self.ffn_l[0](x)
            return x


# ============================================================================
# VÍ DỤ SỬ DỤNG
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("VÍ DỤ: Cuboid Transformer với Context Cross-Attention")
    print("=" * 80)
    
    # Thiết lập
    B, T, H, W, C = 2, 8, 16, 16, 256
    num_weather_features = 10  # VD: temperature, humidity, pressure, etc.
    context_dim = 128
    
    # 1. Tạo dữ liệu giả
    x = torch.randn(B, T, H, W, C)  # Spatiotemporal features
    weather_data = torch.randn(B, num_weather_features)  # Thông tin khí tượng
    
    # 2. Encode thông tin khí tượng thành context embeddings
    weather_encoder = nn.Linear(num_weather_features, context_dim)
    weather_context = weather_encoder(weather_data).unsqueeze(1)  # (B, 1, context_dim)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Weather data shape: {weather_data.shape}")
    print(f"Weather context shape: {weather_context.shape}")
    
    # 3. Tạo model KHÔNG có context cross-attention (như original)
    print("\n" + "-" * 80)
    print("TEST 1: Self-Attention Only (giống original)")
    print("-" * 80)
    
    model_no_context = StackCuboidSelfAttentionWithContext(
        dim=C,
        num_heads=8,
        block_cuboid_size=[(4, 4, 4), (4, 4, 4)],
        block_shift_size=[(0, 0, 0), (2, 2, 2)],
        block_strategy=[('d', 'd', 'd'), ('l', 'l', 'l')],
        use_context_cross_attn=False,  # TẮT context cross-attention
        use_inter_ffn=True,
    )
    
    output_no_context = model_no_context(x)
    print(f"Output shape (no context): {output_no_context.shape}")
    
    # 4. Tạo model CÓ context cross-attention
    print("\n" + "-" * 80)
    print("TEST 2: Self-Attention + Context Cross-Attention")
    print("-" * 80)
    
    model_with_context = StackCuboidSelfAttentionWithContext(
        dim=C,
        num_heads=8,
        block_cuboid_size=[(4, 4, 4), (4, 4, 4)],
        block_shift_size=[(0, 0, 0), (2, 2, 2)],
        block_strategy=[('d', 'd', 'd'), ('l', 'l', 'l')],
        use_context_cross_attn=True,  # BẬT context cross-attention
        context_dim=context_dim,
        context_num_heads=4,
        use_inter_ffn=True,
    )
    
    output_with_context = model_with_context(x, context=weather_context)
    print(f"Output shape (with context): {output_with_context.shape}")
    
    # 5. So sánh
    print("\n" + "=" * 80)
    print("KẾT LUẬN")
    print("=" * 80)
    print(f"✓ Cả 2 model đều hoạt động với input shape: {x.shape}")
    print(f"✓ Model với context có thể kết hợp thông tin khí tượng vào quá trình attention")
    print(f"✓ Model không có context hoạt động giống original CuboidSelfAttention")
    print("\nCách sử dụng trong thực tế:")
    print("  1. Encode thông tin khí tượng (temperature, humidity, etc.) thành vector")
    print("  2. Truyền vector này vào tham số 'context' khi forward")
    print("  3. Model sẽ tự động kết hợp thông tin này qua cross-attention")
