import sys

sys.path.append("/N/slate/tnn3/hoa/server_backup/")
from Model.LDM.cuboid_transformer_unet import CuboidTransformerUNet 
import torch

model = CuboidTransformerUNet(input_shape = [6,80,80,8],
                              target_shape=[1,80,80,8]).to("cuda")
x = torch.rand(1,6,80,80,8).to("cuda")
t = torch.randint(0,1000,(1,)).to("cuda")
out = model(x,t)
breakpoint()