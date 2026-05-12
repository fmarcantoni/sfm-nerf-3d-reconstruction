"""
Author: Filippo Marcantoni (fmarcantoni@wpi.edu), Prahladh Raja (pnamboorkrishnam@wpi.edu) (Group 10)
Course: RBE/CS 549 - Computer Vision (Prof. Nitin Sanket)
Institution: Worcester Polytechnic Institute

-----
Train:
    python Wrapper.py --mode train --data_path ./nerf_synthetic/ship

Test (renders images + saves animated GIF):
    python Wrapper.py --mode test  --data_path ./nerf_synthetic/ship
"""

import argparse
import glob
import random
import contextlib
import json
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from NeRFModel import NeRFmodel

# ── Device setup ──────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Reproducibility ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(0)

# =============================================================================
# Path helpers
# =============================================================================

def resolve_path(path: str) -> str:
    """Return an absolute path; relative paths are anchored to BASE_DIR."""
    path = os.path.expanduser(path)
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(BASE_DIR, path))


def resolve_dataset_path(path: str) -> str:
    """
    Resolve the dataset root directory.
    Handles both absolute paths and common relative-path prefixes (./  ../).
    """
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path

    candidates = [path]
    if path.startswith(("./", ".\\")):
        candidates.append(path[2:])
    if path.startswith(("../", "..\\")):
        candidates.append(path[3:])

    for candidate in candidates:
        resolved = os.path.normpath(os.path.join(BASE_DIR, candidate))
        if os.path.exists(resolved):
            return resolved

    return os.path.normpath(os.path.join(BASE_DIR, candidates[0]))


def str2bool(value) -> bool:
    """Allow boolean arguments from the command line."""
    if isinstance(value, bool):
        return value
    v = value.lower()
    if v in {"true", "1", "yes", "y"}:
        return True
    if v in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value.")


# =============================================================================
# Data loading
# =============================================================================

def loadDataset(data_path: str, mode: str):
    data_path = resolve_dataset_path(data_path)
    transforms_path = os.path.join(data_path, f"transforms_{mode}.json")

    if not os.path.exists(transforms_path):
        raise FileNotFoundError(
            f"Metadata not found at {transforms_path}. "
            "Pass a scene directory such as './nerf_synthetic/ship'."
        )

    with open(transforms_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    images, poses = [], []

    for frame in metadata["frames"]:
        rel = frame["file_path"].replace("./", "") + ".png"
        img_path = os.path.join(data_path, rel)

        img = imageio.imread(img_path).astype(np.float32) / 255.0

        if img.shape[-1] == 4:
            # Composite against white — matches render_rays white background
            rgb, alpha = img[..., :3], img[..., 3:4]
            img = rgb * alpha + (1.0 - alpha)
        else:
            img = img[..., :3]

        images.append((img * 255).astype(np.uint8))
        poses.append(np.array(frame["transform_matrix"], dtype=np.float32))

    h, w = images[0].shape[:2]
    camera_angle_x = metadata["camera_angle_x"]
    focal = 0.5 * w / np.tan(0.5 * camera_angle_x)
    K = np.array(
        [[focal, 0.0,   w / 2.0],
         [0.0,   focal, h / 2.0],
         [0.0,   0.0,   1.0   ]],
        dtype=np.float32,
    )
    return images, poses, (w, h, K)


# =============================================================================
# Ray generation
# =============================================================================

def PixelToRay(camera_info, pose: np.ndarray, pixelPosition):
    """
    Convert pixel (u, v) into a world-space ray (origin, direction).

    Convention — NeRF Blender Synthetic:
      Camera looks in -Z; image rows increase downward; camera Y points up.

        d_cam = [ (u - cx) / fx,  -(v - cy) / fy,  -1.0 ]

    Parameters
    ----------
    camera_info   : (cam_width, cam_height, K)
    pose          : (4, 4) camera-to-world matrix
    pixelPosition : (u, v) column u, row v (0-indexed, v=0 at top)

    Returns
    -------
    ray_origin    : (3,) world-space origin
    ray_direction : (3,) unit world-space direction
    """
    _, _, K = camera_info
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u, v = pixelPosition

    x_cam =  (u - cx) / fx
    y_cam = -(v - cy) / fy          # negate: rows down, camera Y up
    ray_cam = torch.tensor([x_cam, y_cam, -1.0],
                           dtype=torch.float32, device=device)
    ray_cam = ray_cam / torch.norm(ray_cam)

    R = torch.tensor(pose[:3, :3], dtype=torch.float32, device=device)
    t = torch.tensor(pose[:3,  3], dtype=torch.float32, device=device)

    ray_origin = t
    ray_direction = R @ ray_cam
    ray_direction = ray_direction / torch.norm(ray_direction)

    return ray_origin, ray_direction


# =============================================================================
# Batch sampling
# =============================================================================

def generateBatch(images, poses, camera_info, args):
    cam_width, cam_height, _ = camera_info
    origins, directions, gt_colors = [], [], []

    for _ in range(args.n_rays_batch):
        img_idx = random.randint(0, len(images) - 1)
        img = images[img_idx]
        pixel_u = random.randint(0, cam_width  - 1)
        pixel_v = random.randint(0, cam_height - 1)

        ray_o, ray_d = PixelToRay(camera_info, poses[img_idx], (pixel_u, pixel_v))
        gt_rgb = torch.tensor(
            img[pixel_v, pixel_u, :3] / 255.0, dtype=torch.float32, device=device
        )
        origins.append(ray_o)
        directions.append(ray_d)
        gt_colors.append(gt_rgb)

    return (
        torch.stack(origins),
        torch.stack(directions),
        torch.stack(gt_colors),
    )


# =============================================================================
# Volume rendering
# =============================================================================

def render_rays(model: NeRFmodel,
                rays_origin: torch.Tensor,
                rays_direction: torch.Tensor,
                t_vals: torch.Tensor,
                white_bkgd: bool = True):
    """
    Render a batch of rays for given depth samples (paper Eq. 3).

    Inputs
    ------
    model          : NeRFmodel
    rays_origin    : (N, 3)
    rays_direction : (N, 3)
    t_vals         : (N, S)
    white_bkgd     : bool

    Returns
    -------
    rgb_rendered : (N, 3)
    weights      : (N, S)
    """
    N, S = t_vals.shape

    ray_points = rays_origin[:, None, :] + rays_direction[:, None, :] * t_vals[:, :, None]
    ray_dirs_expanded = rays_direction[:, None, :].expand(-1, S, -1)

    # Forward pass through NeRF model
    color_flat, density_flat = model(
        ray_points.reshape(-1, 3),
        ray_dirs_expanded.reshape(-1, 3),
    )

    rgb = color_flat.reshape(N, S, 3)
    sigma = density_flat.squeeze(-1).reshape(N, S)   # σ ≥ 0, straight from model

    # Distances between adjacent samples (δ_i = t_{i+1} − t_i)
    deltas = t_vals[:, 1:] - t_vals[:, :-1]
    delta_inf = torch.full_like(deltas[:, :1], 1e10)
    deltas = torch.cat([deltas, delta_inf], dim=-1)
    # rays are unit-normalised so ||d|| = 1; multiplication is correct but a no-op
    deltas = deltas * torch.norm(rays_direction[:, None, :], dim=-1)

    # Alpha compositing
    alpha = 1.0 - torch.exp(-sigma * deltas)
    alpha = torch.clamp(alpha, 0.0, 1.0)

    T = torch.cumprod(
        torch.cat(
            [torch.ones_like(alpha[:, :1]), torch.clamp(1.0 - alpha, min=1e-10)],
            dim=-1,
        ),
        dim=-1,
    )[:, :-1]

    weights = T * alpha

    acc = torch.sum(weights, dim=-1)
    rgb_rendered = torch.sum(weights[:, :, None] * rgb, dim=-2)

    # Add white background if specified
    if white_bkgd:
        rgb_rendered = rgb_rendered + (1.0 - acc[:, None])

    return rgb_rendered, weights


@torch.no_grad()
def sample_pdf(z_vals_coarse: torch.Tensor,
               weights: torch.Tensor,
               n_fine: int) -> torch.Tensor:
    """
    Hierarchical importance sampling from coarse weights.
    """
    weights = weights[:, 1:-1] + 1e-5
    z_vals_mid = 0.5 * (z_vals_coarse[:, 1:] + z_vals_coarse[:, :-1])

    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)

    N = z_vals_coarse.shape[0]
    u = torch.rand(N, n_fine, device=z_vals_coarse.device)

    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.clamp(inds - 1, min=0)
    above = torch.clamp(inds, max=cdf.shape[-1] - 1)
    inds_g = torch.stack([below, above], dim=-1)

    cdf_g = torch.gather(cdf.unsqueeze(1).expand(-1, n_fine, -1),  2, inds_g)
    bins_g = torch.gather(
        z_vals_mid.unsqueeze(1).expand(-1, n_fine, -1),
        2,
        torch.clamp(inds_g, max=z_vals_mid.shape[-1] - 1),
    )

    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    z_vals_fine = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    return z_vals_fine


# =============================================================================
# Hierarchical render (coarse + fine)
# =============================================================================

def render(model_coarse: NeRFmodel,
           model_fine:   NeRFmodel,
           rays_origin:  torch.Tensor,
           rays_direction: torch.Tensor,
           args,
           white_bkgd: bool = True):
    """
    Two-pass hierarchical NeRF rendering:
    coarse stratified sampling → importance sampling → fine pass.
    """
    N = rays_origin.shape[0]
    Nc = args.n_sample
    Nf = args.n_fine

    # ── 1. Coarse stratified sampling ────────────────────────────────
    z_vals = torch.linspace(args.near, args.far, Nc, device=device)
    z_vals = z_vals.expand(N, Nc)

    mids = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])
    lower = torch.cat([z_vals[:, :1],  mids], dim=-1)
    upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)

    if model_coarse.training:
        t_rand = torch.rand_like(z_vals)
    else:
        t_rand = torch.full_like(z_vals, 0.5)

    z_vals_coarse = lower + (upper - lower) * t_rand

    # ── 2. Coarse render ──────────────────────────────────────────────────────
    rgb_coarse, weights_coarse = render_rays(
        model_coarse, rays_origin, rays_direction, z_vals_coarse,
        white_bkgd=white_bkgd,
    )

    # ── 3. Importance sampling from coarse weights ────────────────────────────
    z_vals_fine = sample_pdf(z_vals_coarse.detach(), weights_coarse.detach(), Nf)

    # ── 4. Combine coarse + fine depths, sort ─────────────────────────────────
    z_vals_combined, _ = torch.sort(
        torch.cat([z_vals_coarse, z_vals_fine], dim=-1), dim=-1
    )

    # ── 5. Fine render (Nc + Nf = 192 samples per ray) ────────────────────────
    rgb_fine, _ = render_rays(
        model_fine, rays_origin, rays_direction, z_vals_combined,
        white_bkgd=white_bkgd,
    )

    return rgb_coarse, rgb_fine


# =============================================================================
# Loss
# =============================================================================

def loss_fn(groundtruth: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    return torch.mean((groundtruth - prediction) ** 2)


# =============================================================================
# Training loop
# =============================================================================

def train(images, poses, camera_info, args):
    model_coarse = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    model_fine = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)

    optimizer = torch.optim.Adam(
        list(model_coarse.parameters()) + list(model_fine.parameters()),
        lr=args.lrate,
        betas=(0.9, 0.999), eps=1e-7,
    )

    # Exponential LR decay: 5e-4 → 5e-5
    gamma = (args.lrate_end / args.lrate) ** (1.0 / args.max_iters)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    ckpt_dir = resolve_path(args.checkpoint_path)
    os.makedirs(ckpt_dir, exist_ok=True)

    # ── Resume from latest checkpoint ────────────────────────────────────────
    start_iter = 0
    ckpt_files = sorted(
        glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pth")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[-1])
    )
    if ckpt_files:
        latest = ckpt_files[-1]
        ckpt = torch.load(latest, map_location=device)
        model_coarse.load_state_dict(ckpt["coarse"])
        model_fine.load_state_dict(ckpt["fine"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_iter = ckpt["iteration"] + 1
        print(f"Resuming from iteration {start_iter} (loaded: {latest})")
    else:
        print("No checkpoint found, starting from scratch.")

    model_coarse.train()
    model_fine.train()

    for iteration in tqdm(range(start_iter, args.max_iters), desc="Training"):

        rays_o, rays_d, rgb_gt = generateBatch(images, poses, camera_info, args)

        rgb_pred_coarse, rgb_pred_fine = render(
            model_coarse, model_fine, rays_o, rays_d, args, white_bkgd=True
        )

        loss_coarse = loss_fn(rgb_gt, rgb_pred_coarse)
        loss_fine = loss_fn(rgb_gt, rgb_pred_fine)
        total_loss = loss_coarse + loss_fine

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        if iteration % 100 == 0:
            current_lr = scheduler.get_last_lr()[0]
            psnr = -10.0 * torch.log10(loss_fine)
            print(
                f"Iter {iteration:6d} | "
                f"Loss coarse: {loss_coarse.item():.6f} | "
                f"Loss fine: {loss_fine.item():.6f} | "
                f"PSNR (fine): {psnr.item():.2f} dB | "
                f"LR: {current_lr:.2e}"
            )

        if iteration % args.save_ckpt_iter == 0:
            ckpt_path = os.path.join(ckpt_dir, f"checkpoint_{iteration}.pth")
            torch.save(
                {
                    "iteration": iteration,
                    "coarse":    model_coarse.state_dict(),
                    "fine":      model_fine.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                ckpt_path,
            )
            print(f"  Saved checkpoint: {ckpt_path}")


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(rendered: np.ndarray, groundtruth: np.ndarray):
    if rendered.shape != groundtruth.shape:
        groundtruth = cv2.resize(groundtruth, (rendered.shape[1], rendered.shape[0]))
    psnr_val = cv2.PSNR(rendered, groundtruth)
    ssim_val = ssim(rendered, groundtruth, channel_axis=-1)
    return psnr_val, ssim_val


# =============================================================================
# Testing / rendering
# =============================================================================

def test(images, poses, camera_info, args):
    model_coarse = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)
    model_fine = NeRFmodel(args.n_pos_freq, args.n_dirc_freq).to(device)

    ckpt_dir = resolve_path(args.checkpoint_path)
    img_dir = resolve_path(args.images_path)

    if args.load_checkpoint:
        ckpt_files = sorted(
            glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pth")),
            key=lambda p: int(
                os.path.splitext(os.path.basename(p))[0].split("_")[-1]
            ),
        )
        if not ckpt_files:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        latest = ckpt_files[-1]
        ckpt = torch.load(latest, map_location=device)
        model_coarse.load_state_dict(ckpt["coarse"])
        model_fine.load_state_dict(ckpt["fine"])
        print(f"Loaded checkpoint: {latest}")

    model_coarse.eval()
    model_fine.eval()
    os.makedirs(img_dir, exist_ok=True)

    cam_width, cam_height, _ = camera_info
    rendered_paths = []
    psnr_list, ssim_list = [], []

    with torch.no_grad():
        for pose_idx, pose in enumerate(tqdm(poses, desc="Rendering")):

            all_origins, all_dirs = [], []
            for pv in range(cam_height):
                for pu in range(cam_width):
                    ro, rd = PixelToRay(camera_info, pose, (pu, pv))
                    all_origins.append(ro)
                    all_dirs.append(rd)

            rays_o = torch.stack(all_origins)
            rays_d = torch.stack(all_dirs)

            chunks_fine = []
            for start in range(0, rays_o.shape[0], args.n_rays_batch):
                end = start + args.n_rays_batch
                _, rgb_fine_chunk = render(
                    model_coarse, model_fine,
                    rays_o[start:end], rays_d[start:end],
                    args, white_bkgd=True,
                )
                chunks_fine.append(rgb_fine_chunk.cpu())

            rendered = torch.cat(chunks_fine, dim=0)
            rendered = rendered.reshape(cam_height, cam_width, 3).numpy()
            rendered = np.clip(rendered, 0.0, 1.0)
            rendered = (rendered * 255).astype(np.uint8)

            out_path = os.path.join(img_dir, f"render_{pose_idx:03d}.png")
            imageio.imwrite(out_path, rendered)
            rendered_paths.append(out_path)

            gt_img = images[pose_idx]
            psnr_val, ssim_val = compute_metrics(rendered, gt_img)
            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)

            print(
                f"  [{pose_idx:03d}] Saved: {out_path} | "
                f"PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f}"
            )

    avg_psnr = float(np.mean(psnr_list))
    avg_ssim = float(np.mean(ssim_list))
    print("\n" + "=" * 55)
    print(f"  Test-set results ({len(psnr_list)} images)")
    print(f"  Average PSNR : {avg_psnr:.4f} dB")
    print(f"  Average SSIM : {avg_ssim:.4f}")
    print("=" * 55)

    _save_gif(rendered_paths, img_dir, resize=args.gif_size)
    print(f"Test rendering complete. Frames saved to {img_dir}.")


def _save_gif(image_paths: list, out_dir: str, resize: int = 400, duration_ms: int = 50):
    if not image_paths:
        print("No rendered images found – skipping GIF creation.")
        return

    gif_path = os.path.join(out_dir, "render.gif")
    new_size = (resize, resize)
    print(f"\nSaving animated GIF ({len(image_paths)} frames) → {gif_path}")

    with contextlib.ExitStack() as stack:
        frames = (
            stack.enter_context(
                Image.open(p).convert("RGB").resize(new_size, Image.Resampling.LANCZOS)
            )
            for p in image_paths
        )
        first = next(frames)
        first.save(
            fp=gif_path, format="GIF",
            append_images=frames, save_all=True,
            duration=duration_ms, loop=0,
        )
    print(f"GIF saved: {gif_path}")


# =============================================================================
# Entry point
# =============================================================================

def main(args):
    print(f"Using device: {device}")
    print("Loading dataset...")
    images, poses, camera_info = loadDataset(args.data_path, args.mode)
    print(
        f"  {len(images)} images loaded | "
        f"image size: {camera_info[1]}×{camera_info[0]}"
    )

    if args.mode == "train":
        print("Starting training (coarse + fine hierarchical NeRF)...")
        train(images, poses, camera_info, args)
    elif args.mode == "test":
        print("Starting test rendering (fine network output)...")
        args.load_checkpoint = True
        test(images, poses, camera_info, args)
    else:
        raise ValueError(f"Unknown mode '{args.mode}'. Choose 'train' or 'test'.")


def configParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Hierarchical NeRF (coarse + fine) — Mildenhall et al. 2020"
    )
    p.add_argument("--data_path", default="./nerf_synthetic/ship")
    p.add_argument("--mode", default="train", choices=["train", "test"])
    p.add_argument("--n_pos_freq", type=int, default=10, help="Frequency bands for γ(x) — paper L=10 → 60-dim")
    p.add_argument("--n_dirc_freq", type=int, default=4, help="Frequency bands for γ(d) — paper L=4  → 24-dim")

    p.add_argument("--lrate", type=float, default=5e-4)
    p.add_argument("--lrate_end", type=float, default=5e-5)
    p.add_argument("--max_iters", type=int, default=25001)

    p.add_argument("--n_rays_batch", type=int, default=32 * 32 * 4, help="Rays per batch — paper uses 4096")
    p.add_argument("--n_sample", type=int, default=64, help="Nc: coarse samples per ray — paper: 64")
    p.add_argument("--n_fine", type=int, default=128, help="Nf: fine samples per ray — paper: 128")

    p.add_argument("--near", type=float, default=2.0)
    p.add_argument("--far", type=float, default=6.0)

    p.add_argument("--checkpoint_path", default="./checkpoints/")
    p.add_argument("--load_checkpoint", type=str2bool, default=True)
    p.add_argument("--save_ckpt_iter", type=int, default=1000)
    p.add_argument("--images_path", default="./output/")
    p.add_argument("--gif_size", type=int, default=400)

    return p


if __name__ == "__main__":
    parser = configParser()
    args   = parser.parse_args()
    main(args)