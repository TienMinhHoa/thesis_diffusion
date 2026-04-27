import torch
import torch.nn.functional as F
from monai.networks.blocks import Convolution, MLPBlock
from torch import alpha_dropout, batch_norm, nn
import importlib.util
# To install xformers, use pip install xformers==0.0.16rc401
import xformers
# if importlib.util.find_spec("xformers") is not None:

import xformers.ops

#     has_xformers = True
# else:
#     xformers = None
#     has_xformers = False
def zero_module(module):
    """
    Zero out the parameters of a module.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

class CrossAttention(nn.Module):
    def __init__(self, 
               query_dim:int,
               cross_attention_dim:int | None= None,
               num_attention_heads: int = 8,
               num_head_channels: int = 64,
               drop_out: float = 0.0,
               upcast_attention: bool = False,
               ):
        super().__init__()
        inner_dim = num_attention_heads * num_head_channels
        cross_attention_dim = cross_attention_dim if cross_attention_dim is not None else query_dim
        self.scale = num_head_channels ** -0.5
        self.num_heads = num_attention_heads
        self.num_head_channels = num_head_channels
        self.upcast_attention = upcast_attention
        
        self.to_q = nn.Linear(query_dim, inner_dim, bias = False)
        self.to_k = nn.Linear(cross_attention_dim, inner_dim, bias = False)
        self.to_v = nn.Linear(cross_attention_dim, inner_dim, bias = False)
        
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(drop_out)
        )
        
    def reshape_heads_to_batch_dim(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape the input tensor from (batch, heads, seq_len, dim) to (batch * heads, seq_len, dim).
        """
        batch_size, seq_len, dim = x.shape
        x = x.reshape(batch_size, seq_len, self.num_heads, dim //self.num_heads)
        x = x.permute(0, 2, 1, 3).reshape(batch_size * self.num_heads, seq_len, dim // self.num_heads)
        return x
    
    
    def reshape_batch_dim_to_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape the input tensor from (batch * heads, seq_len, dim) to (batch, heads, seq_len, dim).
        """
        batch_size, seq_len, dim = x.shape
        x = x.reshape(batch_size // self.num_heads, self.num_heads, seq_len, dim)
        x = x.permute(0, 2, 1, 3).reshape(batch_size // self.num_heads, seq_len, dim * self.num_heads)
        return x
    def _memory_efficient_attention_xformers(
            self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
        ) -> torch.Tensor:
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        x = xformers.ops.memory_efficient_attention(query, key, value, attn_bias=None)
        return x
    def _attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        Compute the attention scores and return the attended values.
        """
        _type = query.dtype
        if self.upcast_attention:
            query = query.float()
            key = key.float()
        # print(query.shape)
        # breakpoint()
        attention_scores = torch.baddbmm(
            input = torch.empty(query.shape[0], query.shape[1], key.shape[1], dtype = _type, device = query.device),
            batch1 = query,
            batch2 = key.transpose(-1, -2),
            beta = 0.0,
            alpha = self.scale
        )
        attention_scores = attention_scores.softmax(dim = -1).to(_type)
        
        x = torch.bmm(attention_scores, value)
        return x
    
    def forward(self,x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        query = self.to_q(x)
        context = context if context is not None else x
        
        key = self.to_k(context)
        value = self.to_v(context)
        
        #Multiheads attention
        query = self.reshape_heads_to_batch_dim(query)
        key = self.reshape_heads_to_batch_dim(key)  
        value = self.reshape_heads_to_batch_dim(value)
        
        x = self._memory_efficient_attention_xformers(0.1*query, key, value)
        
        x = self.reshape_batch_dim_to_heads(x)
        x  = self.to_out(x)
        
        return x
    # x  + 
class BasicTransformerBlock(nn.Module):
    def __init__(self,
               num_channels: int,
               num_attention_heads: int,
               num_head_channels: int,
               drop_out: float = 0.0,
               cross_attention_dim: int | None = None,
               upcast_attention: bool = False,
               ):
        super().__init__()
        self.attn1 = CrossAttention(
            query_dim = num_channels,
            num_attention_heads=num_attention_heads,
            num_head_channels=num_head_channels,
            drop_out=drop_out,
            upcast_attention=upcast_attention
        )
        
        self.ff = MLPBlock(
            hidden_size = num_channels,
            mlp_dim = num_channels * 4, 
            act = "GEGLU",
            dropout_rate = drop_out
        )
        
        self.attn2 = CrossAttention(
            query_dim = num_channels,
            cross_attention_dim = cross_attention_dim,
            num_attention_heads=num_attention_heads,
            num_head_channels=num_head_channels,
            drop_out=drop_out,
            upcast_attention=upcast_attention
        )
        
        self.norm1 = nn.LayerNorm(num_channels)
        self.norm2 = nn.LayerNorm(num_channels)
        self.norm3 = nn.LayerNorm(num_channels)
        
        
    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass through the transformer block.
        """
        # print(x.shape)
        # breakpoint()
        # x = torch.concat((self.norm1(x), context), axis = -1)
        
        ## self attention
        x = self.attn1(self.norm1(x)) + x
        # print(x.shape,context.shape)
        # breakpoint()
        ## cross attention
        x = self.attn2(self.norm2(x), context = context) + x
        
        ## feed forward
        x = self.ff(self.norm3(x)) + x
        
        return x
    
    
class SpatialTransformer(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 num_attention_heads: int,
                 num_head_channels: int,
                 num_layers: int = 1,
                 dropout: float = 0.0,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 cross_attention_dim: int | None = None,
                 upcast_attention: bool = False,
                 ):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.num_attention_heads = num_attention_heads
        self.num_head_channels = num_head_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.norm_num_groups = norm_num_groups
        self.cross_attention_dim = cross_attention_dim
        
        inner_dim = num_attention_heads * num_head_channels
        
        self.norm = nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=norm_eps)
        
        self.proj_in = Convolution(
            spatial_dims = spatial_dims,
            in_channels = in_channels,
            out_channels= inner_dim,
            strides = 1,
            kernel_size= 1,
            padding = 0,
            conv_only = True
        )
        
        self.transformer_blocks = nn.ModuleList([
            BasicTransformerBlock(
                num_channels = inner_dim,
                num_attention_heads = num_attention_heads,
                num_head_channels = num_head_channels,
                drop_out = dropout,
                cross_attention_dim = cross_attention_dim,
                upcast_attention = upcast_attention
            ) for _ in range(num_layers)
        ])
        
        self.proj_out = zero_module(
            Convolution(
                spatial_dims = spatial_dims,
                in_channels = inner_dim,
                out_channels = in_channels,
                strides = 1,
                kernel_size = 1,
                padding = 0,
                conv_only = True
        ))
        
        
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch = channel = height = width = depth = -1
        
        if self.spatial_dims == 2:
            batch, channel, height, width = x.shape
        elif self.spatial_dims == 3:
            batch, channel, depth, height, width = x.shape
            
        residual = x
        # print(x.shape)
        x = self.norm(x)
        x = self.proj_in(x)
        # print("first conv", x.shape)
        if x.shape[-1]==64:
            context = context
        elif x.shape[-1]==32:
            context = F.avg_pool3d(context, (1,2,2))
        elif x.shape[-1]==16:
            context = F.avg_pool3d(context, (1,2,2))
            context = F.avg_pool3d(context, (1,2,2))
        elif x.shape[-1]==8:
            context = F.avg_pool3d(context, (1,2,2))
            context = F.avg_pool3d(context, (1,2,2))
            context = F.avg_pool3d(context, (1,2,2))
        elif x.shape[-1]==4:
            context = F.avg_pool3d(context, (1,2,2))
            context = F.avg_pool3d(context, (1,2,2))
            context = F.avg_pool3d(context, (1,2,2))
            context = F.avg_pool3d(context, (1,2,2))
        # print(context.shape, x.shape)
        
        batch_condition, channel_condition, \
        depth_condition, height_condition, width_condition  = context.shape
        
        inner_dim_condition = context.shape[1]
        context = context.permute(0,3,4,2,1).reshape(batch_condition, 
                                                     height_condition*width_condition*depth_condition, 
                                                     inner_dim_condition)
        
        inner_dim = x.shape[1]
        
        if self.spatial_dims == 2:
            x = x.permute(0,2,3,1).reshape(batch, height*width, inner_dim)
            
        if self.spatial_dims == 3:   
            x = x.permute(0, 3, 4, 2, 1).reshape(batch,  height * width * depth , inner_dim)
        # print(context.shape, x.shape)
        # breakpoint()    
        for block in self.transformer_blocks:
            x = block(x, context = context)   
        # print(x.shape)
        # breakpoint()
        if self.spatial_dims == 2:
            x = x.reshape(batch, height, width, inner_dim).permute(0,3,1,2).contiguous()
        if self.spatial_dims == 3:
            x = x.reshape(batch, height, width, depth, inner_dim).permute(0, 4, 3, 2, 1).contiguous()
        
        x = self.proj_out(x)
        
        return x + residual
    

class AttentionBlock(nn.Module):
    def __init__(self, 
                 spatial_dims: int,
                num_channels: int,
                num_head_channels: int | None = None,
                norm_num_groups: int = 32,
                norm_eps: float = 1e-6
                ):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.num_channels = num_channels
        
        self.num_heads = num_channels // num_head_channels if num_head_channels is not None else 1
        self.scale = num_channels ** -0.5
        
        self.norm = nn.GroupNorm(num_groups = norm_num_groups, num_channels = num_channels, eps = norm_eps)
        
        self.to_q = nn.Linear(num_channels, num_channels)
        self.to_k = nn.Linear(num_channels, num_channels)
        self.to_v = nn.Linear(num_channels, num_channels)
        
        self.proj_attn = nn.Linear(num_channels, num_channels)
        
        
    def reshape_heads_to_batch_dim(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape the input tensor from (batch, heads, seq_len, dim) to (batch * heads, seq_len, dim).
        """
        batch_size, seq_len, dim = x.shape
        x = x.reshape(batch_size, seq_len, self.num_heads, dim // self.num_heads)
        x = x.permute(0, 2, 1, 3).reshape(batch_size * self.num_heads, seq_len, dim // self.num_heads)
        return x
    
    def reshape_batch_dim_to_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape the input tensor from (batch * heads, seq_len, dim) to (batch, heads, seq_len, dim).
        """
        batch_size, seq_len, dim = x.shape
        x = x.reshape(batch_size // self.num_heads, self.num_heads, seq_len, dim)
        x = x.permute(0, 2, 1, 3).reshape(batch_size // self.num_heads, seq_len, dim * self.num_heads)
        return x
    
    def _memory_efficient_attention_xformers(
                self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
            ) -> torch.Tensor:
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        x = xformers.ops.memory_efficient_attention(query, key, value, attn_bias=None)
        return x
    def _attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        Compute the attention scores and return the attended values.
        """
        _type = query.dtype
        query = query.float()
        key = key.float()
        
        attention_scores = torch.baddbmm(
            input = torch.empty(query.shape[0], query.shape[1], key.shape[1], dtype = _type, device = query.device),
            batch1 = query,
            batch2 = key.transpose(-1, -2),
            beta = 0.0,
            alpha = self.scale
        )
        
        attention_scores = attention_scores.softmax(dim = -1).to(_type)
        
        x = torch.bmm(attention_scores, value)
        return x
    

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        batch = channel = height = width = depth = -1
        
        if self.spatial_dims == 2:
            batch, channel, height, width = x.shape
        if self.spatial_dims == 3:    
            batch, channel, height, width, depth = x.shape
            
        x = self.norm(x)
        
        if self.spatial_dims == 2:
            x = x.view(batch, channel, height * width).permute(0, 2, 1)
        if self.spatial_dims == 3:
            x = x.view(batch, channel, height * width * depth).permute(0, 2, 1)
            
        query = self.to_q(x)
        key = self.to_k(x)
        value = self.to_v(x)
        
        #Multiheads attention
        query = self.reshape_heads_to_batch_dim(query)
        key = self.reshape_heads_to_batch_dim(key)  
        value = self.reshape_heads_to_batch_dim(value)
        
        x = self._memory_efficient_attention_xformers(query, key, value)
        
        x = self.reshape_batch_dim_to_heads(x)
        x = x.to(dtype=query.dtype)
        
        if self.spatial_dims == 2:
            x = x.view(batch, height, width, channel).permute(0, 3, 1, 2).contiguous()
        if self.spatial_dims == 3:
            x = x.view(batch, height, width, depth, channel).permute(0, 4, 1, 2, 3).contiguous()    
        
        