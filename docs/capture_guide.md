# Capture and dataset guide

## 1. Choose the object

Start with **one static, matte, well-textured object** about 15–40 cm across. Good examples are a printed box, a sneaker, a toy with painted details, a book with a cover illustration, or a potted plant with a patterned pot.

Avoid these at first. They fail for reasons that are well understood, so they are useful later as a "failure case" experiment:
- shiny or metallic surfaces, glass, transparent plastic (no stable features, view-dependent appearance)
- uniform single-colour objects (no features to match)
- thin structures such as wires or leaves seen edge-on
- anything that moves (pets, people, fabric in a draught)

Put the object on a **textured surface** (newspaper, patterned tablecloth). The background helps SfM register the cameras. Remove the background later if you want, but not before pose estimation.

## 2. Photograph it

| Setting | Recommendation | Why |
|---|---|---|
| Number of photos | 20–40 to start, ~50–80 for a full 360° with two heights | SfM needs every view to share content with its neighbours |
| Overlap | ~60–80 % between consecutive shots (about one step of 10–15° around the object) | Feature matches need common surface |
| Path | Walk a full circle at one height, then a second circle higher (looking down ~30–45°) | Two rings constrain geometry far better than one |
| Distance | Keep it roughly constant; object fills ~50–70 % of the frame | Consistent scale helps matching |
| Focus/exposure | Tap-to-focus on the object, then **lock AE/AF** if your phone allows it | Constant exposure and focus improve matching and NeRF colour consistency |
| Lighting | Diffuse, constant light (overcast daylight, or indoors without harsh spots); no flash | Moving shadows and highlights break photometric consistency |
| Zoom | **Do not zoom**; use one lens (1×) and the same orientation (all landscape or all portrait) | One camera model makes calibration easier (single_camera in COLMAP) |
| Motion | Move **the camera**, not the object. Hold still for each shot | Turning the object while the background stays still confuses SfM |
| Format | JPEG. On iPhone set *Settings → Camera → Formats → Most Compatible* (HEIC is not readable by OpenCV) | |

Video is an alternative: film a slow 360° orbit (two heights), then extract frames, e.g.
`ffmpeg -i mug.mp4 -vf fps=6 data/input_images/mug_v1/frame_%05d.png`.
Video frames are softer than photos, so the absolute blur threshold rejects them. Use
`--sharpest-per 3` instead: it keeps the sharpest frame of each group of 3 consecutive frames
(about 2 frames per second of video at fps=6).

## 3. Name and organise

Copy the photos from the phone **without** messaging apps, because those recompress and strip EXIF. Use a USB cable, `adb pull`, or cloud storage at original quality.

```
data/input_images/
└── <object>_<version>/          e.g. mug_v1/, sneaker_v1/
    ├── IMG_0001.jpg
    └── ...
```

One folder holds one object and one capture session. Never mix sessions. Original file names can stay as they are, because the preprocessing step renames to `img_0001.jpg …` in sorted order and records the mapping in `manifest.json`.

## 4. Check quality

```bash
python -m src.preprocessing --input data/input_images/mug_v1 --name mug_v1
```

The command writes:
- `data/processed_images/mug_v1/images/` with the accepted images, resized to ≤1600 px on the long side
- `data/processed_images/mug_v1/quality_report.csv`, which has per-image blur, exposure and contrast scores and flags
- `data/processed_images/mug_v1/manifest.json`, which records the summary, the warnings and the exact config used
- `reports/figures/mug_v1_contact_sheet.jpg`, a thumbnail grid (green = accepted, red = rejected)

Exit codes are 0 for OK, 1 for an error, and 2 when the dataset was built with warnings (for example, too few images).

**Tune the blur threshold on your own photos.** Open the contact sheet, find the sharpest and the visibly blurry shots, and set `--blur-threshold` between their scores. The default (60) was set on synthetic images only.

Note that preprocessing rewrites JPEGs and does not keep EXIF. COLMAP then cannot use the phone's focal-length tag and estimates focal length itself. That works with enough good views. If registration is poor, run `python -m src.colmap_pipeline` directly on the original photos (EXIF kept) and compare.

## 5. Training and evaluation views (for Day 3–4)

Nerfstudio holds out views for evaluation itself (`ns-train … nerfstudio-data --eval-mode fraction --train-split-fraction 0.9`, or `interval`). PSNR/SSIM are computed on those held-out images with `ns-eval`. They measure **image** quality, not geometric accuracy.

## 6. When reconstruction fails

| Symptom (Day 2) | Likely cause | Fix |
|---|---|---|
| Few images registered, several separate models | Gaps in overlap | Add photos between the gaps; use the sequential or exhaustive matcher |
| Zero or one model with < 50 % of the images | Low texture or reflective object | Add a textured background or markers (stickers, newspaper) |
| Warped or "doubled" geometry | Object moved, or lighting changed during capture | Recapture in one session with fixed lighting |
| Many images rejected as blurry | Hand shake or low light, or threshold too strict for this camera | Look at the contact sheet. If they look sharp, set `--blur-threshold` near the median score; for video frames use `--sharpest-per 3` |
| Most images flagged `overexposed` | White background or strong light saturates >10 % of the pixels | Not a rejection reason by itself, but saturated areas have no features: lower exposure, use a textured background |
