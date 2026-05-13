# RBE/CS 549 Computer Vision - Project 2: Buildings built in minutes - Structure from Motion (SfM) and NeRF

**Author:** Filippo Marcantoni, Prahladh Raja (pnamboorkrishnam@wpi.edu) (fmarcantoni@wpi.edu) (Group 10)  
**Course:** RBE/CS 549 - Computer Vision (Prof. Nitin Sanket)  
**Institution:** Worcester Polytechnic Institute

---
# Phase 1
---

## Overview

This project implements a complete classical incremental **Structure from Motion (SfM)** pipeline that simultaneously recovers a sparse 3-D scene model and the camera poses from a set of 2-D images. SfM is a foundational technique in computer vision with applications in autonomous driving, augmented reality and robotics.

Given five pre-rectified images of Unity Hall at WPI and their pre-computed SIFT feature matches, the pipeline implements every stage from scratch — from RANSAC outlier rejection through to sparse bundle adjustment — and produces a set of output visualisation figures at each step.

![Bundle Adjustment](./images/bundle_adjustment.png)  
*Figure 1: Point cloud reconstructed before and after applying Bundle Adjustment*

---

## Pipeline

The pipeline follows the incremental SfM algorithm and consists of nine stages:

1. **RANSAC Outlier Rejection:** Robust filtering of SIFT correspondences across all image pairs using the symmetric epipolar distance.
2. **Fundamental Matrix Estimation:** Normalised 8-point algorithm with isotropic point normalisation and rank-2 enforcement.
3. **Essential Matrix Computation:** `E = K^T F K` with singular values corrected to `(1, 1, 0)`.
4. **Camera Pose Extraction:** Four pose hypotheses `(C, R)` recovered from `E` via SVD.
5. **Linear Triangulation:** DLT triangulation for all four hypotheses to evaluate cheirality.
6. **Pose Disambiguation:** Cheirality test selects the hypothesis maximising in-front points for both cameras.
7. **Non-Linear Triangulation:** Levenberg-Marquardt refinement minimises reprojection error for each 3-D point.
8. **Incremental Registration via PnP:** For each new camera, PnP-RANSAC then Non-linear PnP refinement via quaternion LM. New 3-D points are triangulated from all previous camera pairs and filtered.
9. **Sparse Bundle Adjustment:** Sparse LM optimisation jointly refining all cameras and points.

---

## Key Features

1. **Normalised 8-Point Algorithm:** Isotropic normalisation before solving improves numerical conditioning.
2. **Symmetric Epipolar Distance:** Used as the RANSAC inlier criterion; computed in pixel coordinates.
3. **LinearPnP Sign Disambiguation:** Both signs of the DLT solution are evaluated; cheirality selects the physically correct one — without this, camera 4 places itself behind the scene.
4. **Gauge-Fixed Bundle Adjustment:** Camera 0 is frozen throughout BA to remove the 7-DoF gauge ambiguity that otherwise causes all cameras to collapse onto a single point.
5. **BA Reprojection Gating:** Observations with initial reprojection error > 20 px are excluded from the BA problem to prevent corrupted tracks from distorting the global estimate.
6. **Feature Track Propagation:** A global track dictionary links 2-D observations across images to 3-D points, enabling robust 2D-3D correspondence assembly for PnP.

---

## Code Structure

```
Group10_p2.zip
├── Phase1/
│   ├── EstimateFundamentalMatrix.py            ← Normalised 8-point algorithm
│   ├── GetInlierRANSAC.py                      ← RANSAC, symmetric epipolar distance
│   ├── EssentialMatrixFromFundamentalMatrix.py ← E = K^T F K, rank correction
│   ├── ExtractCameraPose.py                    ← 4 pose hypotheses from E
│   ├── LinearTriangulation.py                  ← DLT triangulation
│   ├── DisambiguateCameraPose.py               ← Cheirality-based disambiguation
│   ├── NonlinearTriangulation.py               ← LM reprojection refinement
│   ├── LinearPnP.py                            ← DLT-PnP + sign fix + PnP-RANSAC
│   ├── NonlinearPnP.py                         ← Quaternion LM PnP refinement
│   ├── BuildVisibilityMatrix.py                ← I×J binary visibility matrix
│   ├── BundleAdjustment.py                     ← Gauge-fixed sparse LM BA
│   ├── Visualization.py                        ← All output figures
│   └── Wrapper.py                              ← Full pipeline orchestration
├── Report.pdf
└── README.md
```

---

## How to Run

### 1. Create Virtual Environment

```bash
conda create -n sfm-env python=3.11 -y
conda activate sfm-env
pip install --upgrade pip
```

or

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install numpy opencv-python scipy
```

### 3. Run the Pipeline

* **Input Data:** Set the path to the data folder on line 322 of `Wrapper.py`:

```python
data_dir = "/path/to/P2Data"   # ← change to your data directory
```

* Optionally enable Bundle Adjustment (disabled by default) on line 68:

```python
ENABLE_BA = True   # default: False
```

* **Output Data:** All figures are saved to `<data_dir>/outputs/`, created automatically.

```bash
cd Group10_p2/Phase1
python3 Wrapper.py
```
---

# Phase 2: NeRF: Neural Radiance Fields for View Synthesis

Implementation of **"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"**  
Mildenhall et al., ECCV 2020 · [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)

---

## Overview

This repository contains an implementation from-scratch in PyTorch of vanilla NeRF.  
Given a sparse set of posed RGB images of a scene, the model learns a continuous 5D volumetric scene representation (3D position + 2D viewing direction → colour + density) and synthesises photorealistic novel views via differentiable volume rendering.

![Lego GIF](./images/lego.gif)  
*Figure 2: Resulting GIF of Lego dataset.*

![Ship GIF](./images/ship.gif)  
*Figure 3: Resulting GIF of Ship dataset.*

---

## Project Structure

```
Group10_p2.zip
├── Phase1/
├── Phase2/
│   ├── Wrapper.py                  # Training loop, volume rendering, test rendering, GIF export
│   ├── NeRFModel.py                # MLP architecture with positional encoding 
│   ├── checkpoints/                # Saved .pth checkpoints
│   └── output/                     # Rendered PNG frames + render.gif
├── nerf_synthetic/
│   └── lego/
│       ├── transforms_train.json
│       ├── transforms_test.json
│       ├── train/   r_*.png
│       └── test/    r_*.png
├── Report.pdf
└── README.md
```

---

## Requirements

```
python  >= 3.8
torch   >= 1.12
numpy
imageio
Pillow
tqdm
scikit-image
opencv-python
```

Install all dependencies:

```bash
pip install torch torchvision numpy imageio Pillow tqdm scikit-image opencv-python
```

---

## Dataset

This implementation uses the **NeRF Blender Synthetic** dataset. Download it from the [original NeRF project page](https://www.matthewtancik.com/nerf) or via:

```bash
wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip
unzip nerf_example_data.zip
```

Place the scene folder at `./nerf_synthetic/ship/` (or pass a custom path via `--data_path`).

---

## Usage

### Training

```bash
python Wrapper.py --mode train \
                  --data_path ./nerf_synthetic/ship \
                  --max_iters 100000 \
                  --n_rays_batch 4096 \
                  --n_sample 64 \
                  --n_fine 128 \
                  --lrate 5e-4 \
                  --lrate_end 5e-5 \
                  --checkpoint_path ./checkpoints/ \
                  --save_ckpt_iter 1000
```

Training logs loss and PSNR every 100 iterations and saves a `.pth` checkpoint every `--save_ckpt_iter` steps. Training automatically resumes from the latest checkpoint if one is found.

> **Note on iteration count.** The paper trains for 100k–300k iterations to reach ~28–32 dB PSNR on the Realistic Synthetic scenes. At lower iterations the network is severely undertrained and renders will remain blurry regardless of other settings.

### Testing & GIF Generation

```bash
python Wrapper.py --mode test \
                  --data_path ./nerf_synthetic/ship \
                  --checkpoint_path ./checkpoints/ \
                  --images_path ./output/ \
                  --gif_size 400
```

This will:
1. Load the **latest** checkpoint automatically.
2. Render all test poses as `render_000.png … render_NNN.png` inside `--images_path`.
3. Compile all frames into `./output/render.gif` (resized to `--gif_size × --gif_size`).
4. Print per-image and average PSNR / SSIM to stdout.

---

## Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_path` | `./nerf_synthetic/ship` | Scene root directory |
| `--mode` | `train` | `train` or `test` |
| `--n_pos_freq` | `10` | Frequency bands L for γ(x) → 60-dim encoding |
| `--n_dirc_freq` | `4` | Frequency bands L for γ(d) → 24-dim encoding |
| `--lrate` | `5e-4` | Adam initial learning rate |
| `--lrate_end` | `5e-5` | Adam final learning rate (exponential decay) |
| `--max_iters` | `10001` | Training iterations (paper: 100k–300k) |
| `--n_rays_batch` | `4096` | Rays sampled per batch (paper: 4096) |
| `--n_sample` | `64` | Coarse samples per ray Nc (paper: 64) |
| `--n_fine` | `128` | Fine samples per ray Nf (paper: 128) |
| `--near` | `2.0` | Near bound for ray marching |
| `--far` | `6.0` | Far bound for ray marching |
| `--checkpoint_path` | `./checkpoints/` | Checkpoint save/load directory |
| `--load_checkpoint` | `True` | Auto-resume from latest checkpoint |
| `--save_ckpt_iter` | `1000` | Save a checkpoint every N iterations |
| `--images_path` | `./output/` | Output directory for PNGs and GIF |
| `--gif_size` | `400` | GIF frame size in pixels (square) |

---

## Pipeline Overview

```
Input images + poses
        │
        ▼
  Camera rays  (PixelToRay)
        │  d_cam = [(u−cx)/fx,  −(v−cy)/fy,  −1.0]  → rotated to world space
        ▼
  Stratified coarse sampling  [near, far]
        │
        ▼
  Positional encoding  γ(x) ∈ ℝ60,  γ(d) ∈ ℝ27
        │
        ▼
  NeRF MLP  →  (σ, feature)  →  concat γ(d)  →  RGB 
        │  8 FC-ReLU layers, skip at layer 5, ReLU on σ
        ▼
  Volume rendering  →  Ĉc(r)  +  weights
        │
        ▼
  Importance sampling  →  fine samples 
        │
        ▼
  Fine MLP  →  Ĉf(r)    (Nc + Nf = 192 samples per ray)
        │
        ▼
  MSE loss  =  ‖Ĉc(r) − C(r)‖²  +  ‖Ĉf(r) − C(r)‖²
        │
        ▼
  Adam optimiser
```
---

## MLP Architecture
The NeRF MLP maps a positionally-encoded 3D point γ(x) ∈ ℝ⁶⁰ and viewing direction γ(d) ∈ ℝ²⁴ to volume density σ and view-dependent RGB colour.
Show Image

![MLP Architecture](./images/MLP_architecture.png)  
*Figure 4: NeRF MLP Architecture*

Eight fully-connected ReLU layers (width 256) process the position encoding, with a skip connection concatenating the input at layer 5. Volume density σ is predicted after layer 8 (ReLU-gated). The viewing direction encoding is then concatenated to the feature vector and passed through one additional layer to predict RGB (Sigmoid output). Both coarse and fine networks share this architecture.

---

## References

```bibtex
@inproceedings{mildenhall2020nerf,
  title     = {NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis},
  author    = {Mildenhall, Ben and Srinivasan, Pratul P. and Tancik, Matthew and
               Barron, Jonathan T. and Ramamoorthi, Ravi and Ng, Ren},
  booktitle = {ECCV},
  year      = {2020}
}
```
