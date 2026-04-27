import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.my_ldm.attention import *
from Model.my_ldm.ldm_modules import *
from Model.my_ldm.Unet import *

if __name__ == "__main__":

    unet = DiffusionModelUnet(
            with_conditioning=True,
            cross_attention_dim=4,
            img_size = (60,60),
            spatial_dims=3,
            in_channels=4,
            out_channels=4,
            num_res_blocks=2,
            num_channels=(64, 256, 256, 256),
            attention_levels=(True, True, True, True),
            num_head_channels=(8, 8, 8, 8),
        ).to("cuda")
    
    x = torch.rand(2,4,6,60,60).to("cuda")
    t = torch.randint(0,1000,(2,)).to("cuda")    
    context = torch.rand(2,4,6,60,60).to("cuda")
    
    out = unet(x, t, context = context)
    print(out.shape)  # Expected output shape: (2, 1, 6, 64, 64)
    
    out = torch.sum(out)
    out.backward()
    breakpoint()