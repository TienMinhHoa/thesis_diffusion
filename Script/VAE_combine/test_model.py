"""
Quick test script to verify model loading and basic inference
"""
import torch
import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.VAE.autoencoder_kl import AutoencoderKL
from omegaconf import OmegaConf

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load config
print("Loading config...")
oc_from_file = OmegaConf.load("/N/slate/tnn3/hoa/server_backup/Script/VAE_combine/cfg.yaml")
model_cfg = oc_from_file["model"]

# Initialize model
print("Initializing model...")
model = AutoencoderKL(
    down_block_types=model_cfg["down_block_types"],
    in_channels=model_cfg["in_channels"],
    block_out_channels=model_cfg["block_out_channels"],
    act_fn=model_cfg["act_fn"],
    latent_channels=model_cfg["latent_channels"],
    up_block_types=model_cfg["up_block_types"],
    norm_num_groups=model_cfg["norm_num_groups"],
    layers_per_block=model_cfg["layers_per_block"],
    out_channels=model_cfg["out_channels"],
).to(device)

# Load weights
print("Loading checkpoint...")
checkpoint_path = "/N/slate/tnn3/hoa/server_backup/Script/VAE_combine/vae.pt"
state_dict = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(state_dict)
model.eval()

print("\n✓ Model loaded successfully!")

# Test with dummy input
print("\nTesting with dummy input...")
dummy_input = torch.randn(2, 2, 240, 240).to(device)  # bs=2, channels=2, 240x240
with torch.no_grad():
    output = model(sample=dummy_input, sample_posterior=False, return_posterior=False)

print(f"Input shape: {dummy_input.shape}")
print(f"Output shape: {output.shape}")
print(f"Output channels: {output.shape[1]}")
print(f"  - Channel 0 (Binary): range [{output[:, 0].min().item():.3f}, {output[:, 0].max().item():.3f}]")
print(f"  - Channel 1 (Regression): range [{output[:, 1].min().item():.3f}, {output[:, 1].max().item():.3f}]")

# Apply sigmoid to binary channel
import torch.nn.functional as F
binary_prob = torch.sigmoid(output[:, 0])
print(f"\nAfter sigmoid on binary channel: range [{binary_prob.min().item():.3f}, {binary_prob.max().item():.3f}]")

# Combine
combined = binary_prob.unsqueeze(1) * output[:, 1:2]
print(f"Combined (binary * regression) shape: {combined.shape}")
print(f"Combined range: [{combined.min().item():.3f}, {combined.max().item():.3f}]")

print("\n✓ All tests passed!")
