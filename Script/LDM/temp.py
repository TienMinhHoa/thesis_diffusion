import sys

sys.path.append("/N/slate/tnn3/hoa/server_backup/")
from Model.LDM.cuboid_transformer_unet import CuboidTransformerUNet 
import torch

model = CuboidTransformerUNet(input_shape = [6,80,80,8],
                              target_shape=[6,80,80,8]).to("cuda")
cond = torch.rand(2,6,80,80,8).to("cuda")
x = torch.rand(2,6,80,80,8).to("cuda")
t = torch.randint(0,1000,(2,)).to("cuda")
out = model(x,t,cond)
loss = torch.nn.functional.mse_loss(out, cond)
loss.backward()
breakpoint()