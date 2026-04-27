import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Callable, Optional
from metpy.calc import specific_humidity_from_dewpoint
from metpy.units import units
# =========================
# Meteorological fields (sequence)
# =========================
@dataclass
class MetFieldsSeq:
    # All are channel-last: [B, T, H, W, 1]
    q: torch.Tensor
    u10: torch.Tensor
    v10: torch.Tensor
    u100: torch.Tensor
    v100: torch.Tensor
    ET: torch.Tensor


def _as_btchw1(x: torch.Tensor) -> torch.Tensor:
    """
    Ensure x is [B, T, H, W, 1].
    """
    assert x.ndim == 5, f"Expected 5D tensor, got {x.shape}"
    assert x.shape[-1] == 1, f"Expected last channel=1, got {x.shape}"
    return x


def _seq_to_nchw(x_bt_hw1: torch.Tensor) -> torch.Tensor:
    """
    [B,T,H,W,1] -> [B*T, 1, H, W] for conv2d
    """
    x = _as_btchw1(x_bt_hw1)
    B, T, H, W, _ = x.shape
    return x.permute(0, 1, 4, 2, 3).contiguous().view(B * T, 1, H, W)


def _nchw_to_seq(x_nchw: torch.Tensor, B: int, T: int) -> torch.Tensor:
    """
    [B*T,1,H,W] -> [B,T,H,W,1]
    """
    _, _, H, W = x_nchw.shape
    x = x_nchw.view(B, T, 1, H, W).permute(0, 1, 3, 4, 2).contiguous()
    return x


def _central_diff_x_seq(field: torch.Tensor, dx: float) -> torch.Tensor:
    """
    Central diff along x (width) for sequence field [B,T,H,W,1]
    """
    field = _as_btchw1(field)
    B, T, H, W, _ = field.shape
    f = _seq_to_nchw(field)

    k = torch.tensor([[-0.5, 0.0, 0.5]], device=f.device, dtype=f.dtype).view(1, 1, 1, 3) / dx
    f_pad = F.pad(f, (1, 1, 0, 0), mode="replicate")
    out = F.conv2d(f_pad, k)

    return _nchw_to_seq(out, B, T)


def _central_diff_y_seq(field: torch.Tensor, dy: float) -> torch.Tensor:
    """
    Central diff along y (height) for sequence field [B,T,H,W,1]
    """
    field = _as_btchw1(field)
    B, T, H, W, _ = field.shape
    f = _seq_to_nchw(field)

    k = torch.tensor([[-0.5], [0.0], [0.5]], device=f.device, dtype=f.dtype).view(1, 1, 3, 1) / dy
    f_pad = F.pad(f, (0, 0, 1, 1), mode="replicate")
    out = F.conv2d(f_pad, k)

    return _nchw_to_seq(out, B, T)


def _dt_seq(q: torch.Tensor, dt: float) -> torch.Tensor:
    """
    Time derivative for q sequence [B,T,H,W,1].
    Use:
      - forward diff at k=0
      - backward diff at k=T-1
      - central diff inside
    """
    q = _as_btchw1(q)
    B, T, H, W, _ = q.shape

    if T == 1:
        return torch.zeros_like(q)

    dqdt = torch.empty_like(q)

    # k=0: forward
    dqdt[:, 0] = (q[:, 1] - q[:, 0]) / dt

    # k=T-1: backward
    dqdt[:, T - 1] = (q[:, T - 1] - q[:, T - 2]) / dt

    # interior: central
    if T > 2:
        dqdt[:, 1:T-1] = (q[:, 2:T] - q[:, 0:T-2]) / (2.0 * dt)

    return dqdt


def _snr_phys_scale(alpha_bar: torch.Tensor,
                    base_scale: float,
                    snr_min: float = 0.05,
                    snr_max: float = 1.0) -> torch.Tensor:
    """
    alpha_bar: [B,1,1,1,1] broadcastable to z_t.
    Return w(t) small when noise is huge (SNR low), larger near end.
    """
    snr = alpha_bar / (1.0 - alpha_bar + 1e-8)
    w = (snr - snr_min) / (snr_max - snr_min + 1e-8)
    w = w.clamp(0.0, 1.0)
    return base_scale * w


def _gather_alpha_bar(alphas_cumprod: torch.Tensor,
                      t: torch.Tensor,
                      B: int,
                      device: torch.device,
                      dtype: torch.dtype) -> torch.Tensor:
    """
    Returns alpha_bar shaped [B,1,1,1,1] on correct device/dtype.
    """
    if not torch.is_tensor(t):
        t = torch.tensor(t, device=device)

    t = t.to(device=device)
    if t.ndim == 0:
        a = alphas_cumprod[int(t.item())].to(device=device, dtype=dtype).expand(B)
    else:
        # t is [B]
        a = alphas_cumprod.to(device=device)[t.long()].to(dtype=dtype)

    return a.view(B, 1, 1, 1, 1)

def _snr_scale(alpha_bar, base_scale, snr_min=0.05, snr_max=1.0):
    snr = alpha_bar / (1.0 - alpha_bar + 1e-8)
    w = (snr - snr_min) / (snr_max - snr_min + 1e-8)
    return (base_scale * w.clamp(0.0, 1.0))

def moisture_balance_cond_fn_seq_z0pred(
    cond,
    z_t: torch.Tensor,                  # [B,T,H,W,C] noisy latent
    t: torch.Tensor,                    # scalar or [B]
    *,
    unet_z0: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    vae_decode: Callable[[torch.Tensor], torch.Tensor],
    alphas_cumprod: torch.Tensor,
    met: MetFieldsSeq,
    p_channel: int = 0,
    dt: float = 0.5,
    dx: float = 1.0,
    dy: float = 1.0,
    lambda_phys: float = 1.0,
    guidance_scale: float = 1.0,
    normalize_grad: bool = True,
    grad_clip_norm: Optional[float] = None,
):
    """
    Physics guidance when UNet predicts z0 directly.
    Residual uses moisture conservation Eq.(9). :contentReference[oaicite:1]{index=1}
    Returns guidance tensor same shape as z_t.
    """

    assert z_t.ndim == 5, f"Expected [B,T,H,W,C], got {z_t.shape}"
    B,Tpred,H,W,C = z_t.shape

    with torch.enable_grad():
        z_in = z_t.detach().requires_grad_(True)
        # 1) UNet predicts z0 directly (MUST stay connected to z_in)
        z0_pred = unet_z0(z_in, t, cond)
        assert z0_pred.shape == z_in.shape, f"unet_z0 output {z0_pred.shape} must match {z_in.shape}"
        if not z0_pred.requires_grad:
            raise RuntimeError("z0_pred does not require grad. unet_z0 likely uses no_grad/detach inside.")

        # 2) Decode predicted clean latent -> radar frames
        x0_hat = vae_decode(z0_pred)  # expect [B,T,H_img,W_img,C_img]
        if not x0_hat.requires_grad:
            raise RuntimeError("x0_hat does not require grad. vae_decode likely runs under no_grad/detach.")

        P_hat = x0_hat[..., p_channel:p_channel+1]  # [B,T,H_img,W_img,1]

        # 3) Build moisture residual Eq.(9) on each predicted frame :contentReference[oaicite:2]{index=2}
        dqdt = _dt_seq(met.q, dt=dt)
        dqdx = _central_diff_x_seq(met.q, dx=dx)
        dqdy = _central_diff_y_seq(met.q, dy=dy)

        Rq = (
            -dqdt
            - met.u10  * dqdx - met.v10  * dqdy
            - met.u100 * dqdx - met.v100 * dqdy
            + met.ET
            - P_hat
        )
        per_sample = (Rq ** 2).mean(dim=(1,2,3,4))  # [B]
        loss = (lambda_phys * per_sample).sum()

        if not loss.requires_grad:
            raise RuntimeError("loss has no grad_fn. Something detached in the chain.")

        # 5) grad w.r.t current z_t
        grad = torch.autograd.grad(loss, z_in, retain_graph=False, create_graph=False)[0]

        # 6) schedule guidance by noise level (optional nhưng rất nên có)
        a_bar = _gather_alpha_bar(alphas_cumprod, t, B, z_in.device, z_in.dtype)
        w = _snr_scale(a_bar, base_scale=guidance_scale)  # [B,1,1,1,1]

        # 7) normalize/clip
        if normalize_grad:
            gnorm = grad.reshape(B, -1).norm(dim=1).view(B,1,1,1,1)
            grad = grad / (gnorm + 1e-6)

        if grad_clip_norm is not None:
            gnorm = grad.reshape(B, -1).norm(dim=1) + 1e-6
            factor = (grad_clip_norm / gnorm).clamp(max=1.0)
            grad = grad * factor.view(B,1,1,1,1)

        # maximize log p_phys ~ -loss => guidance = -∇loss
        return -w * grad



def test():
    print("=== Example: Moisture Balance Guidance ===\n")
    
    # Setup dimensions
    B = 2          # batch size
    T = 6          # time steps (6 frames)
    H = 64         # spatial height
    W = 64         # spatial width
    C_latent = 4   # latent channels
    C_output = 1   # output channels (precipitation)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # 1) Create dummy meteorological fields [B, T, H, W, 1]
    print("Creating meteorological fields...")
    met = MetFieldsSeq(
        q=torch.randn(B, T, H, W, 1, device=device) * 0.01 + 0.015,     # specific humidity (kg/kg)
        u10=torch.randn(B, T, H, W, 1, device=device) * 5.0,            # 10m u-wind (m/s)
        v10=torch.randn(B, T, H, W, 1, device=device) * 5.0,            # 10m v-wind (m/s)
        u100=torch.randn(B, T, H, W, 1, device=device) * 10.0,          # 100m u-wind (m/s)
        v100=torch.randn(B, T, H, W, 1, device=device) * 10.0,          # 100m v-wind (m/s)
        ET=torch.abs(torch.randn(B, T, H, W, 1, device=device)) * 0.002 # evapotranspiration (mm/hr)
    )
    print(f"  q shape: {met.q.shape}, mean: {met.q.mean():.5f}")
    print(f"  u10 shape: {met.u10.shape}, mean: {met.u10.mean():.3f}")
    print(f"  ET shape: {met.ET.shape}, mean: {met.ET.mean():.5f}\n")
    
    # 2) Create dummy latent code z_t [B, T, H, W, C_latent] (noisy latent)
    print("Creating noisy latent z_t...")
    z_t = torch.randn(B, T, H, W, C_latent, device=device)
    print(f"  z_t shape: {z_t.shape}\n")
    
    # 3) Mock UNet that predicts z0 from z_t
    def mock_unet_z0(z: torch.Tensor, t: torch.Tensor, cond) -> torch.Tensor:
        """
        Dummy UNet: [B,T,H,W,C_latent], timestep -> [B,T,H,W,C_latent]
        In reality, this would be a learned denoising network
        """
        # Simple passthrough with small modification
        return z * 0.9 + torch.randn_like(z) * 0.1
    
    print("Mock UNet created (predicts z0 from z_t)\n")
    
    # 4) Mock VAE decoder: converts latent to precipitation field
    def mock_vae_decode(z: torch.Tensor) -> torch.Tensor:
        """
        Dummy VAE decoder: [B,T,H,W,C_latent] -> [B,T,H,W,C_output]
        In reality, this would be a learned decoder network
        """
        B, T, H, W, C_lat = z.shape
        # Simple projection to output channels
        x = z[..., :C_output]  # take first channel as precipitation
        # Apply sigmoid to constrain to [0,1] range then scale to mm/hr
        x = torch.sigmoid(x) * 50.0  # up to 50 mm/hr
        return x
    
    print("Mock VAE decoder created (latent -> precipitation)\n")
    
    # 5) Create dummy alpha_bar schedule (for diffusion)
    num_steps = 1000
    alphas_cumprod = torch.linspace(0.999, 0.01, num_steps, device=device)
    t = torch.tensor(500, device=device)  # middle timestep
    print(f"Diffusion schedule: {num_steps} steps, testing at t={t.item()}\n")
    
    # 6) Compute guidance
    print("Computing moisture balance guidance...")
    cond = None  # dummy condition
    guidance = moisture_balance_cond_fn_seq_z0pred(
        cond=cond,
        z_t=z_t,
        t=t,
        unet_z0=mock_unet_z0,
        vae_decode=mock_vae_decode,
        alphas_cumprod=alphas_cumprod,
        met=met,
        p_channel=0,
        dt=1.0,              # 1 hour in hours
        dx=1.0,              # 1 km grid spacing
        dy=1.0,              # 1 km grid spacing
        lambda_phys=1.0,     # physics weight
        guidance_scale=1.0,  # overall guidance strength
        normalize_grad=True,
        grad_clip_norm=10.0
    )
    
    print(f"  guidance shape: {guidance.shape}")
    print(f"  guidance mean: {guidance.mean():.6f}")
    print(f"  guidance std: {guidance.std():.6f}")
    print(f"  guidance min: {guidance.min():.6f}")
    print(f"  guidance max: {guidance.max():.6f}\n")
    
    # 7) Show how to use guidance in diffusion sampling
    print("Usage in diffusion sampling:")
    print("  z_t_next = z_t - step_size * (unconditional_score + guidance)")
    print("  Where guidance helps enforce moisture balance equation\n")
    
    print("=== Example Complete ===")


if __name__ == "__main__":
    test()