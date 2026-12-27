# 3D Object Reconstruction from Multiple 2D Views

Master 2 IASD project, Computer Vision and Image Processing module.
This is a hybrid pipeline. Classical Structure-from-Motion (COLMAP via pycolmap) recovers the camera poses and a sparse 3D point cloud. A neural radiance field (Nerfstudio / Nerfacto, trained on a Colab GPU) then synthesises novel views. A Streamlit application demonstrates the whole chain.

## Status: what is implemented and verified

| Component | Status | How it was verified |
|---|---|---|
| Image validation & preprocessing (OpenCV) | ✅ implemented | unit tests (synthetic images) |
| Two-view geometry experiment (SIFT/ORB, F, E, pose, triangulation) | ✅ implemented | pose compared with ground truth |
| SfM: features, matching, incremental mapping, export (pycolmap, CPU) | ✅ implemented | synthetic scene: all views registered, focal length recovered within 2 % |
| Geometric accuracy vs. reference (Umeyama alignment, point-to-surface) | ✅ implemented | synthetic scene with exact ground truth |
| Poisson mesh + diagnostics + PLY/OBJ/GLB export (Open3D) | ✅ implemented | tests |
| Export to Nerfstudio (`transforms.json`) + Colab package | ✅ implemented | camera-convention test |
| Nerfacto training notebook (Colab) | ⚠️ written, **not executed** (no GPU during development) | notebook validated, code cells parse |
| Dense MVS (COLMAP PatchMatch) | ⚠️ needs CUDA, so it is an optional Colab cell, not executed | — |
| Streamlit app (upload, background jobs, viewer, downloads, Colab import) | ✅ implemented | every page rendered in automated tests |
| Experiments runner + results generator | ✅ implemented | run on the synthetic dataset (`reports/results_synthetic_reference.md`) |
| Results on **your** object, NeRF metrics | ❌ to be produced by you | follow the plan below |

## Architecture

```
 phone photos ─► preprocessing.py ─► colmap_pipeline.py ─► mesh_processing.py      LOCAL (CPU)
   (or synthetic.py)   validate,         SIFT, matching,       Poisson mesh,
                       resize, report    incremental SfM       diagnostics, export
                                          │      │
                                          │      └─► evaluation.py (accuracy if ground truth)
                                          ▼
                              <name>_nerfstudio.zip (images + transforms.json + sparse model)
                                          │  manual upload
                                          ▼
                              notebooks/training.ipynb                               COLAB (GPU)
                              ns-train nerfacto → ns-eval → ns-render → ns-export
                              [optional dense MVS]
                                          │  manual download: nerf_results.zip
                                          ▼
 app.py (Streamlit) ◄── nerf_training.py import ◄──────────────────────────────────  LOCAL
   jobs run in a separate process (reconstruction.py) → status.json polled by the app
```

The local app never accesses the Colab GPU directly. Data moves through two zip files that you transfer yourself.

## Installation (Kali Linux)

```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip libgl1 libegl1 libgomp1
cd 3d-reconstruction-project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # ~600 MB, mostly Open3D
pip freeze > requirements.lock.txt
python scripts/check_env.py              # OK for numpy/cv2/pycolmap/open3d; CUDA warnings are normal
python -m pytest -q                      # expected: 41 passed (torch installed) (~40-90 s)
git init && git add . && git commit -m "Initial project"
```

| Problem | Fix |
|---|---|
| `externally-managed-environment` | Activate the venv: `source .venv/bin/activate` |
| `No module named 'src'` | Run from the project root with `python -m src.<module>` |
| Open3D: `libGL`/`libEGL` error | `sudo apt install -y libgl1 libegl1 libgomp1` |
| Open3D install killed (RAM) | `pip install --no-cache-dir open3d` |
| `pycolmap` too old (API errors) | `pip install -U "pycolmap>=3.12"` |

## Live demonstration (Friday) — start here

```bash
./demo.sh        # starts the app on http://localhost:8501 and prints the phone URL
```
Page **« Démo en direct »**: upload a video (or photos) filmed on the spot, click
« Lancer », watch each stage with its duration, then rotate the 3D result.
GPU variant (Colab/Kaggle, inside the notebook): `notebooks/demo_gpu_colab.ipynb`.

**My own neural network** (NeRF written from scratch in PyTorch, `src/tiny_nerf.py`):
train once on Colab with `notebooks/my_nerf_colab.ipynb`, copy the `.pt` into `outputs/models/`,
then page **« Mon réseau de neurones »** predicts new views live on the CPU.
Laptop install: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
French explanations: `reports/mon_reseau.md`.
Full French guide: **`reports/demo_live.md`** (scenario, test objects, errors, plan B, oral explanations).

## Quick demo (5 minutes, no photos needed)

```bash
python -m src.synthetic --output data/input_images/synthetic_box --n-views 24
python -m src.reconstruction --input data/input_images/synthetic_box --name synthetic_box
streamlit run app.py                     # http://localhost:8501 → Results
```

## Your own object: commands step by step

Read `docs/capture_guide.md`, then photograph 25–40 views on two rings and copy them to `data/input_images/mug_v1/`.

```bash
# 1. Check the photos (contact sheet: reports/figures/mug_v1_contact_sheet.jpg)
python -m src.preprocessing --input data/input_images/mug_v1 --name mug_v1

# 2. Full local pipeline (preprocess → SfM → mesh → Nerfstudio export → zip)
python -m src.reconstruction --input data/input_images/mug_v1 --name mug_v1
#    → outputs/jobs/<id>_mug_v1/ : colmap/sparse_points.ply, mesh/mesh.glb, mug_v1_nerfstudio.zip

# 3. Look at it
python -m src.visualization --cloud outputs/jobs/<id>_mug_v1/colmap/sparse_points.ply \
       --cameras outputs/jobs/<id>_mug_v1/colmap/cameras.json          # Open3D window
#    or: streamlit run app.py → Results

# 4. OpenCV two-view experiment (figures for the report)
python -m src.feature_matching --img1 data/processed_images/mug_v1/images/img_0001.jpg \
       --img2 data/processed_images/mug_v1/images/img_0002.jpg --out-dir outputs/matching/mug_v1

# 5. Neural rendering on Colab: open notebooks/training.ipynb in Colab (T4 GPU),
#    upload <id>_mug_v1/mug_v1_nerfstudio.zip, run all, download nerf_results.zip, then:
python -m src.nerf_training import --zip ~/Downloads/nerf_results.zip --name mug_v1

# 6. Experiments (number of images, resolution, matcher), then the results tables
python scripts/run_experiments.py --images outputs/jobs/<id>_mug_v1/dataset/images --tag mug_v1
python scripts/run_experiments.py --images data/input_images/synthetic_box --tag synthetic \
       --gt data/input_images/synthetic_box/ground_truth
python scripts/make_results_md.py        # → reports/results.md (real numbers only)
```

If SfM fails or registers less than ~70 % of the images, see the table at the end of `docs/capture_guide.md`.

## Remaining plan (from today)

| Day | Task | Output |
|---|---|---|
| 1 | Install, tests, synthetic demo; **photograph your object** | `pytest` passes, photos in `data/input_images/` |
| 2 | Pipeline on your photos; recapture if registration < 70 %; two-view figures | job folder, contact sheet, epipolar figures |
| 3 | Colab: run the notebook (smoke test with `ITERS=2000` first, then 10–15k) | `nerf_results.zip` |
| 4 | Import NeRF results, run the experiments, `make_results_md.py` | `reports/results.md` |
| 5 | Fill in the `[À COMPLÉTER]` parts of `reports/rapport.md` with your numbers and figures, rehearse with `reports/demo_checklist.md` | report + slides |

If Colab fails entirely, the project is still complete without it. You have SfM, the mesh, geometric evaluation, the experiments and the app. Report the attempt and the error honestly in the "Limites" section.

## Une image → 3D (TripoSR, modèle pré-entraîné)

Nouvelle page de l'application : on donne **une seule photo**, le modèle pré-entraîné
TripoSR (Stability AI et Tripo AI, licence MIT) estime la forme 3D complète.
Calcul sur Colab (`notebooks/triposr_colab.ipynb`) ou sur le PC après
`bash scripts/install_triposr.sh`. Guide complet : `reports/une_image_3d.md`.

## Project layout

```
demo.sh                      start script for the live demo
app.py                       Streamlit entry point: page config, theme, grouped navigation
app_pages.py                 laboratory pages + navigation table (NAV) + page links
ui_theme.py                  design system: CSS layer and shared components (headers, stages, QR…)
.streamlit/config.toml       theme tokens (colours, fonts, radii) read by Streamlit
static/fonts/                DM Sans, Fraunces, JetBrains Mono (OFL), served locally: works offline
docs/design_system.md        design decisions, tokens, components, references
live_demo.py                 « Démo en direct » page (video/photos in, live stages, results)
ui_common.py                 shared Streamlit helpers
src/video.py                 sharp-frame extraction from an orbit video
configs/default.yaml         thresholds and paths (override with --config configs/local.yaml)
src/config.py                configuration loading
src/preprocessing.py         validation, blur/exposure/texture, resize, masks, reports
src/synthetic.py             synthetic scene with exact ground truth
src/feature_matching.py      OpenCV two-view geometry (educational)
src/colmap_pipeline.py       pycolmap SfM, dense MVS (CUDA), Nerfstudio export
src/mesh_processing.py       Open3D cleaning, Poisson, diagnostics, PLY/OBJ/GLB
src/evaluation.py            alignment, accuracy, ns-eval parsing, results CSV
src/visualization.py         Plotly figures and Open3D viewer
src/reconstruction.py        end-to-end pipeline, background jobs (status.json)
src/nerf_training.py         Colab package, Nerfstudio commands, results import
notebooks/demo_gpu_colab.ipynb  live demo on a Colab/Kaggle GPU (same pipeline, in the notebook)
src/notebook_demo.py         helpers for that notebook
src/tiny_nerf.py             MY neural network: NeRF from scratch (PyTorch), training + prediction
nerf_page.py                 « Mon réseau de neurones » page (live prediction with the saved model)
notebooks/my_nerf_colab.ipynb  training of my network on a Colab GPU
requirements-nerf.txt        PyTorch (CPU) for local prediction
notebooks/training.ipynb     Nerfacto training / evaluation / rendering / export (Colab)
scripts/check_env.py         environment report
scripts/run_experiments.py   experiments → outputs/metrics/experiments.csv
scripts/make_results_md.py   real results → reports/results.md
tests/                       automated tests (53 passing on 2026-12-27)
docs/capture_guide.md        photography, dataset organisation, troubleshooting
reports/rapport.md           academic report (French) with [À COMPLÉTER] markers
reports/presentation.md      defense slides (Marp)
reports/demo_checklist.md    demonstration checklist
reports/demo_live.md         live demonstration guide (French)
reports/results_synthetic_reference.md   results measured during development (synthetic)
```

## References

- J. L. Schönberger, J.-M. Frahm. *Structure-from-Motion Revisited*. CVPR 2016. — https://colmap.github.io/
- J. L. Schönberger et al. *Pixelwise View Selection for Unstructured Multi-View Stereo*. ECCV 2016.
- B. Mildenhall et al. *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. ECCV 2020.
- T. Müller et al. *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. SIGGRAPH 2022.
- J. T. Barron et al. *Mip-NeRF 360*. CVPR 2022.
- M. Tancik et al. *Nerfstudio: A Modular Framework for Neural Radiance Field Development*. SIGGRAPH 2023. — https://docs.nerf.studio/
- D. G. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV 2004.
- R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*. Cambridge University Press, 2004.
- D. Nistér. *An Efficient Solution to the Five-Point Relative Pose Problem*. TPAMI 2004.
- M. Kazhdan, H. Hoppe. *Screened Poisson Surface Reconstruction*. ACM TOG 2013.
- S. Umeyama. *Least-Squares Estimation of Transformation Parameters Between Two Point Patterns*. TPAMI 1991.
- OpenCV: https://docs.opencv.org/ · Open3D: https://www.open3d.org/docs/
