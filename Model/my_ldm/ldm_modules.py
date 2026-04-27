
import torch
import torch.nn.functional as F
from monai.networks.blocks import Convolution, MLPBlock
from monai.networks.layers.factories import Pool
from torch import alpha_dropout, batch_norm, nn


import sys

sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.my_ldm.attention import *


class Downsample(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 num_channels: int,
                 use_conv: bool = True,
                 out_channels: int | None= None,
                 padding = 1):
        super().__init__()
        self.num_channels = num_channels
        self.out_channels = out_channels if out_channels is not None else num_channels
        if use_conv:
            self.op = Convolution(
                spatial_dims = spatial_dims,
                in_channels = self.num_channels,
                out_channels= self.out_channels,
                strides = (1,2,2),
                kernel_size = 3,
                padding = padding,
                conv_only = True
            )
        else:
            if self.num_channels != self.out_channels:
                raise ValueError("num_channels and out_channels must be equal when use_conv=False")
            self.op = Pool[Pool.AVG, spatial_dims](kernel_size=2, stride=2)
        
    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        del emb
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Input number of channels ({x.shape[1]}) is not equal to expected number of channels "
                f"({self.num_channels})"
            )
        return self.op(x)
    
class Upsample(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 use_conv: bool,
                 num_channels: int,
                 out_channels: int | None = None,
                 padding:int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.out_channels = out_channels if out_channels is not None else num_channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = Convolution(
                spatial_dims = spatial_dims,
                in_channels = self.num_channels,
                out_channels= self.out_channels,
                strides = 1,
                kernel_size = 3,
                padding = padding,
                conv_only = True
            )
        else:
            self.conv = None
            
    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        del emb
        dtype = x.dtype
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Input number of channels ({x.shape[1]}) is not equal to expected number of channels "
                f"({self.num_channels})"
            )
        x = F.interpolate(x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest")
        
        if dtype == torch.bfloat16:
            x = x.to(dtype)
        if self.use_conv:
            x = self.conv(x)
        return x
    
    
class ResnetBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 temb_channels: int,
                 out_channels: int | None = None,
                 up: bool = False,
                 down: bool = False,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.temb_channels = temb_channels
        self.up = up
        self.down = down
        
        self.norm1 = nn.GroupNorm(
            num_groups=norm_num_groups,
            num_channels=self.in_channels,
            eps=norm_eps,
        
        )
        self.nonlinearity = nn.SiLU()
        self.conv1 = Convolution(
            spatial_dims=self.spatial_dims,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            strides = 1,
            kernel_size=3,
            padding=1,
            conv_only=True
        )
        
        self.upsample = self.downsample = None
        
        if self.up:
            self.upsample = Upsample(spatial_dims, in_channels, use_conv=False)
        elif self.down:
            self.downsample = Downsample(spatial_dims, in_channels, use_conv=False)
            
        self.time_emb_proj = nn.Linear(temb_channels, self.out_channels)
        
        self.norm2 = nn.GroupNorm(
            num_groups=norm_num_groups,
            num_channels=self.out_channels,
            eps=norm_eps,
        )
        self.conv2 = Convolution(
            spatial_dims=self.spatial_dims,
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            strides = 1,
            kernel_size=3,
            padding=1,
            conv_only=True
        )
        
        if self.out_channels == self.in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = Convolution(
                spatial_dims=self.spatial_dims,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                strides = 1,
                kernel_size=1,
                padding=0,
                conv_only=True
            )    
    
    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        h = x
        h = self.norm1(h)
        h = self.nonlinearity(h)
        
        if self.upsample is not None:
            if h.shape[0] >= 64:
                x = x.contiguous()
                h = h.contiguous()
                
            x = self.upsample(x)
            h = self.upsample(h)
            
        elif self.downsample is not None:
            x = self.downsample(x)
            h = self.downsample(h)
            
        h = self.conv1(h)
        
        if self.spatial_dims == 2:
            temb = self.time_emb_proj(self.nonlinearity(emb))[:,:,None,None]
        else:
            temb = self.time_emb_proj(self.nonlinearity(emb))[:, :, None, None, None]
            
        h = h + temb
        
        h = self.norm2(h)
        h = self.nonlinearity(h)
        h = self.conv2(h)
        
        return self.skip_connection(x) + h
    
    
class DownBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 out_channels: int,
                 temb_channels: int,
                 num_res_blocks: int = 1,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 add_downsample: bool = True,
                 resblock_updown: bool = False,
                 downsample_padding: int = 1,
                 ):
        super().__init__()
        
        self.resblock_updown = resblock_updown
        resnets = []
        
        for i in range(num_res_blocks):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    temb_channels=temb_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
        self.resnets = nn.ModuleList(resnets)
        
        if add_downsample:
            if self.resblock_updown:
                self.downsample = ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    down=True,
                )
            else:
                self.downsample = Downsample(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    padding=downsample_padding
                )
        else:
            self.downsample = None
            
    
    def forward(self, x: torch.Tensor, temb: torch.Tensor, context: torch.Tensor):
        del context
        output_states = []
        for resnet in self.resnets:
            x = resnet(x, temb)
            output_states.append(x)
        
        if self.downsample is not None:
            x = self.downsample(x, temb)
            output_states.append(x)
        return x, output_states
    
    
class AttnDownBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 out_channels: int,
                 temb_channels: int,
                 num_res_blocks: int = 1,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 add_downsample: bool = True,
                 resblock_updown: bool = False,
                 downsample_padding: int = 1,
                 num_head_channels: int = 1,):
        super().__init__()
        
        self.resblock_updown = resblock_updown
        resnets = []
        attentions = []
        
        for i in range(num_res_blocks):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    temb_channels=temb_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
            attentions.append(
                AttentionBlock(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    num_head_channels=num_head_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        
        if add_downsample:
            if self.resblock_updown:
                self.downsample = ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    down=True
                )
            else:
                self.downsample = Downsample(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    padding=downsample_padding
                )
        else:
            self.downsample = None
            
    def forward(self, x: torch.Tensor, temb: torch.Tensor, context: torch.Tensor):
        del context
        output_states = []
        for resnet, attn in zip(self.resnets, self.attentions):
            x = resnet(x, temb)
            x = attn(x)
            output_states.append(x)
        
        if self.downsample is not None:
            x = self.downsample(x, temb)
            output_states.append(x)
            
        return x, output_states
        
class CrossAttnDownBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 out_channels: int,
                 temb_channels: int,
                 num_res_blocks: int = 1,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 add_downsample: bool = True,
                 resblock_updown: bool = False,
                 downsample_padding: int = 1,
                 num_head_channels: int = 1,
                 transformer_num_layers: int= 1,
                 cross_attention_dim: int | None = None,
                 upcast_attention: bool = False,
                 dropout_cattn: float = 0.0,
                 ):
        super().__init__()
        self.resblock_updown = resblock_updown
        resnets = []
        attentions = []
        for i in range(num_res_blocks):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    temb_channels=temb_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
            attentions.append(
                SpatialTransformer(
                    spatial_dims = spatial_dims,
                    in_channels = out_channels,
                    num_attention_heads= out_channels // num_head_channels,
                    num_head_channels = num_head_channels,
                    num_layers = transformer_num_layers,
                    norm_num_groups= norm_num_groups,
                    norm_eps = norm_eps,
                    cross_attention_dim = cross_attention_dim,
                    upcast_attention = upcast_attention,
                    dropout = dropout_cattn
                )
            )
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        
        if add_downsample:
            if self.resblock_updown:
                self.downsample = ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    down=True
                )
            else:
                self.downsample = Downsample(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    padding=downsample_padding
                )
        else:
            self.downsample = None
            
    def forward(self, x: torch.Tensor, temb: torch.Tensor, context: torch.Tensor):
        output_states = []
        for resnet, attn in zip(self.resnets, self.attentions):
            x = resnet(x, temb)
            x = attn(x, context = context)
            output_states.append(x)
        
        if self.downsample is not None:
            x = self.downsample(x, temb)
            output_states.append(x)
            
        return x, output_states
        
class AttnMidBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 temb_channels: int,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 num_head_channels: int = 1,):
        super().__init__()
        
        self.resnet1 = ResnetBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            temb_channels=temb_channels,
            out_channels=in_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps
        )
        
        self.attention = AttentionBlock(
            spatial_dims=spatial_dims,
            num_channels=in_channels,
            num_head_channels=num_head_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps
        )
        
        self.resnet2 = ResnetBlock(
            spatial_dims = spatial_dims,
            in_channels = in_channels,
            temb_channels = temb_channels,
            out_channels = in_channels,
            norm_num_groups = norm_num_groups,
            norm_eps = norm_eps
        )
        
    def forward(self, x: torch.Tensor, temb: torch.Tensor, context: torch.Tensor):
        del context
        x = self.resnet1(x, temb)
        x = self.attention(x)
        x = self.resnet2(x, temb)
        
        return x
    
class CrossAttnMidBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 temb_channels: int,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 num_head_channels: int = 1,
                 transformer_num_layers: int= 1,
                 cross_attention_dim: int | None = None,
                 upcast_attention: bool = False,
                 dropout_cattn: float = 0.0,):
        super().__init__()
        
        self.attention = None
        
        self.resnet1 = ResnetBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            temb_channels=temb_channels,
            out_channels=in_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps
        )
        
        self.attention = SpatialTransformer(
            spatial_dims = spatial_dims,
            in_channels = in_channels,
            num_attention_heads= in_channels // num_head_channels,
            num_head_channels = num_head_channels,
            num_layers = transformer_num_layers,
            norm_num_groups= norm_num_groups,
            norm_eps = norm_eps,
            cross_attention_dim = cross_attention_dim,
            upcast_attention = upcast_attention,
            dropout = dropout_cattn
        )
        
        self.resnet2 = ResnetBlock(
            spatial_dims = spatial_dims,
            in_channels = in_channels,
            temb_channels = temb_channels,
            out_channels = in_channels,
            norm_num_groups = norm_num_groups,
            norm_eps = norm_eps
        )
    
    def forward(self, x: torch.Tensor, temb: torch.Tensor, context: torch.Tensor):
        x = self.resnet1(x, temb)
        x = self.attention(x, context = context)
        x = self.resnet2(x, temb)
        
        return x
    
class UpBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 out_channels: int,
                 prev_output_channel: int,
                 temb_channels: int,
                 num_res_blocks: int = 1,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 add_upsample: bool = True,
                 resblock_updown: bool = False,
                ):
        super().__init__()
        
        self.resblock_updown = resblock_updown
        
        resnets = []
        
        for i in range(num_res_blocks):
            res_skip_channels = in_channels if (i == num_res_blocks -1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels
            resnets.append(
                ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    temb_channels=temb_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
        self.resnets = nn.ModuleList(resnets)
        
        if add_upsample:
            if resblock_updown:
                self.upsampler = ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    up=True
                )
            else:
                self.upsampler = Upsample(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv = True,
                    out_channels=out_channels,
                )
        else:
            self.upsampler = None
    def forward(self, x: torch.Tensor, 
                temb: torch.Tensor, 
                context: torch.Tensor,
                res_hidden_states_list: list[torch.Tensor]):
        del context
        for resnet in self.resnets:
            res_hidden_states = res_hidden_states_list.pop()
            x = torch.cat([x, res_hidden_states], dim=1)
            
            x = resnet(x, temb)
            
        if self.upsampler is not None:
            x = self.upsampler(x, temb)
        return x
    
class AttnUpBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 out_channels: int,
                 prev_output_channel: int,
                 temb_channels: int,
                 num_res_blocks: int = 1,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 add_upsample: bool = True,
                 resblock_updown: bool = False,
                 num_head_channels: int = 1,):
        super().__init__()
        
        self.resblock_updown = resblock_updown
        
        resnets = []
        attentions = []
        
        for i in range(num_res_blocks):
            res_skip_channels = in_channels if (i == num_res_blocks -1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels
            resnets.append(
                ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=res_skip_channels + resnet_in_channels,
                    temb_channels=temb_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
            attentions.append(
                AttentionBlock(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    num_head_channels=num_head_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        
        if add_upsample:
            if resblock_updown:
                self.upsampler = ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    up=True
                )
            else:
                self.upsampler = Upsample(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv = True,
                    out_channels=out_channels,
                )
        else:
            self.upsampler = None
    
    def forward(self, x: torch.Tensor, 
                temb: torch.Tensor, 
                context: torch.Tensor,
                res_hidden_states_list: list[torch.Tensor]):
        del context
        for resnet, attn in zip(self.resnets, self.attentions):
            res_hidden_states = res_hidden_states_list.pop()
            x = torch.cat([x, res_hidden_states], dim=1)
            
            x = resnet(x, temb)
            x = attn(x)
            
        if self.upsampler is not None:
            x = self.upsampler(x, temb)
        return x
    
    
class CrossAttnUpBlock(nn.Module):
    def __init__(self,
                 spatial_dims: int,
                 in_channels: int,
                 out_channels: int,
                 prev_output_channel: int,
                 temb_channels: int,
                 num_res_blocks: int = 1,
                 norm_num_groups: int = 32,
                 norm_eps: float = 1e-6,
                 add_upsample: bool = True,
                 resblock_updown: bool = False,
                 num_head_channels: int = 1,
                 transformer_num_layers: int= 1,
                 cross_attention_dim: int | None = None,
                 upcast_attention: bool = False,
                 dropout_cattn: float = 0.0,):
        super().__init__()
        
        self.resblock_updown = resblock_updown
        
        resnets = []
        attentions = []
        
        for i in range(num_res_blocks):
            res_skip_channels = in_channels if (i == num_res_blocks -1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels
            print(f"{i}. res_skip_channels: {res_skip_channels}, resnet_in_channels: {resnet_in_channels}")
            resnets.append(
                ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=res_skip_channels + resnet_in_channels,
                    temb_channels=temb_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps
                )
            )
            attentions.append(
                SpatialTransformer(
                    spatial_dims = spatial_dims,
                    in_channels = out_channels,
                    num_attention_heads= out_channels // num_head_channels,
                    num_head_channels = num_head_channels,
                    num_layers = transformer_num_layers,
                    norm_num_groups= norm_num_groups,
                    norm_eps = norm_eps,
                    cross_attention_dim = cross_attention_dim,
                    upcast_attention = upcast_attention,
                    dropout = dropout_cattn
                )
            )
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        
        if add_upsample:
            if resblock_updown:
                self.upsampler = ResnetBlock(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    up=True
                )
            else:
                self.upsampler = Upsample(
                    spatial_dims = spatial_dims,
                    num_channels = out_channels,
                    use_conv = True,
                    out_channels= out_channels 
                )
        else:
            self.upsampler = None
            
    def forward(self, x: torch.Tensor, 
                temb: torch.Tensor, 
                context: torch.Tensor,
                res_hidden_states_list: list[torch.Tensor]):
        for resnet, attn in zip(self.resnets, self.attentions):
            res_hidden_states = res_hidden_states_list.pop()
            # print(x.shape, res_hidden_states.shape)
            x = torch.cat([x, res_hidden_states], dim=1)
            # print("affter cat", x.shape, res_hidden_states.shape)
            x = resnet(x, temb)
            # print("affter resnet", x.shape, res_hidden_states.shape)
            x = attn(x, context = context)
            # print("affter attn", x.shape, res_hidden_states.shape)
            
        if self.upsampler is not None:
            x = self.upsampler(x, temb)
            # print("affter up", x.shape, res_hidden_states.shape)
        # breakpoint()
        return x
    
    