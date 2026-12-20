# Video Stabilization & Motion Smoothing

Classical OpenCV & NumPy video stabilization pipeline that chains Shi-Tomasi corner detection, forward-backward checked pyramidal Lucas-Kanade optical flow, center-referenced RANSAC similarity estimation (`estimateAffinePartial2D`), dual trajectory smoothers (causal 1D Kalman vs. zero-phase Gaussian moving average), and a binary-search border-free auto-zoom solver. Outputs stabilized and side-by-side comparison videos plus an OpenCV-rendered 3×3 diagnostic panel covering trajectories, Interframe Transformation Fidelity (ITF), second-derivative jitter, and RANSAC inliers. Built for CSE381 at MSA University.

![Video stabilization 3x3 diagnostic panel showing optical flow, temporal averages, trajectories, ITF, jitter, and inlier ratios](demo.jpg)

## Pipeline
1. **Feature tracking:** Shi-Tomasi corners tracked with pyramidal Lucas-Kanade (`winSize=(21, 21)`, `maxLevel=3`) and filtered by a forward-backward round-trip error cap (`1.5 px`).
2. **Motion estimation:** `cv2.estimateAffinePartial2D` with RANSAC (`3.0 px` threshold), re-centered around `(w/2, h/2)` to decouple roll from translation.
3. **Dual smoothing:** Compares a causal 1D constant-position Kalman filter (zero lookahead) against a zero-phase edge-padded Gaussian smoother (`radius=15`).
4. **Border-free warping:** Solves the minimum uniform centered zoom via binary search (`max_zoom=1.25`) so inverse-mapped corners stay inside the source frame before applying `cv2.warpAffine`.

## Results (Handheld Forward-Walking Hallway Test)

| Metric | Value |
| :--- | :--- |
| Frames processed | `185` (`Frame 0`–`184`) · `[paste from Colab]` px @ `[paste from Colab]` fps |
| Runtime / throughput | `[paste from Colab]` s (`[paste from Colab]` fps) |
| Valid tracking steps | `[paste from Colab]` / `184` · Mean inliers `[paste from Colab]` (`f88`: `94%`) |
| Auto-zoom / crop ratio | `[paste from Colab]`x (area kept: `[paste from Colab]%`, capped: `[paste from Colab]`) |
| Center-crop ITF (mean PSNR) | Raw `[paste from Colab]` dB → Stab `[paste from Colab]` dB (`[paste from Colab]` dB) |
| Translation jitter RMS (`px/f²`) | Raw `[paste from Colab]` · Kalman `[paste from Colab]` · Gauss `[paste from Colab]` |
| Rotation jitter RMS (`deg/f²`) | Raw `[paste from Colab]` · Kalman `[paste from Colab]` · Gauss `[paste from Colab]` |
| 20-frame temporal avg sharpness (`Lap`) | Raw `11` → Stabilized `7` |

**Panel-observed trajectory & curve ranges:**
* **X trajectory:** axis `-74.1` to `34.4` px
* **Y trajectory:** axis `-27.4` to `331.3` px (steady forward-walking drift)
* **Roll angle:** axis `-0.8` to `5.3` deg
* **ITF consecutive PSNR:** axis `20.2` to `39.0` dB (`Stab` tracks above `Raw` across most steps)
* **Translation jitter `|d²p/dt²|`:** axis `-0.12` to `1.79` px/f² (sharp `Raw` footstep spikes flattened by both smoothers)
* **RANSAC inlier ratio:** plotted across all `184` steps well above the `63.6%` lower axis bound (`101.9` upper tick reflects 8% plot padding)

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/video-stabilizer.git](https://github.com/MohamedAshraf760/video-stabilizer.git)
cd video-stabilizer
pip install -r requirements.txt
python video_stabilizer.py --video input.mp4
```
Optional flags:
```bash
python video_stabilizer.py --video input.mp4 --smoother kalman --gauss-radius 15 --max-zoom 1.25 --max-frames 240
```
Outputs written to `outputs/`: `*_panel.jpg`, `*_stabilized.mp4`, and `*_compare.mp4` (note: OpenCV uses `mp4v` for local playback; transcode to H.264 if embedding on the web).

## What I learned & limitations
Comparing the two smoothers on the same trajectory makes causal lag immediately visible: the real-time Kalman filter trails behind `Raw` on footstep reversals and the steady Y ramp, whereas the offline zero-phase Gaussian filter stays centered with no phase shift while producing comparable jitter suppression. Walking straight down a glossy hallway also exposed the fundamental limit of 2D rigid stabilization (`dx, dy, da`): because forward motion creates 3D parallax and radial scale expansion (not uniform frame translation), the 20-frame stabilized average dropped in Laplacian variance (`11` → `7`) due to uncompensated zoom blur and bilinear resampling inside `cv2.warpAffine`.

## Built with
Python · OpenCV · NumPy

## License
MIT
