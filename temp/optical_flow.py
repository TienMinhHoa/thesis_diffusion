import torch

print("start")
state_dict = torch.load("/N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/64_channels/checkpoints/epoch=288.ckpt", 
                        map_location='cpu',weights_only=False)['state_dict']
new_dict = {}
for k,v in state_dict.items():
    if "loss" in k or "torch_nn_module." not in k:
        continue
    new_key = k.replace("torch_nn_module.","")
    new_dict[new_key] = v
    
torch.save(new_dict,"/N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/64_channels/vae.pt")