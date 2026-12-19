> **Live demo: follow `reports/demo_live.md` (French).** This checklist is the short version.

# Demonstration checklist

## The day before
- [ ] `source .venv/bin/activate && python -m pytest -q` shows all tests passed
- [ ] `python scripts/check_env.py` shows no `[MISS]`
- [ ] At least one **finished** job on your real object in `outputs/jobs/`, plus the synthetic job (fallback)
- [ ] NeRF results imported (`outputs/nerf/<name>/`), and the video plays in the app
- [ ] `python scripts/make_results_md.py` run; report numbers match `reports/results.md`
- [ ] Slides exported to PDF; report exported (`pandoc reports/rapport.md -o rapport.docx`)
- [ ] Copy of the project + PDFs on a USB stick (in case the laptop fails)
- [ ] Short screen recording of the app (backup if live demo fails)

## Just before
- [ ] Laptop on power, notifications off, terminal font enlarged
- [ ] `streamlit run app.py` started, browser open on **Overview**
- [ ] A folder of ~20 photos ready for a live upload (small, so the job takes < 1 min)
- [ ] Open3D view ready: `python -m src.visualization --cloud <job>/colmap/sparse_points.ply --cameras <job>/colmap/cameras.json`

## Live demo script (≈ 4 min)
1. **Overview**: pipeline and what runs where (local CPU vs Colab GPU)
2. **New reconstruction**: upload the photos, show the previews and the warning for too few images, start the job
3. **Jobs**: progress bar and log, updating live (the interface does not block)
4. **Results** (use the pre-computed job on your object): metrics, contact sheet, 3D viewer with cameras, mesh view, downloads (PLY/GLB)
5. **Neural rendering**: imported Nerfacto run, video, PSNR/SSIM; then say: "this measures images, not geometry"
6. **Experiments**: the table and the curve of registration vs. number of images

## If something goes wrong
| Problem | Fallback |
|---|---|
| Live job fails or is slow | Show the pre-computed job; explain the failure from the log (that is also a result) |
| Plotly viewer slow | Use the Open3D window, or the screenshot in the slides |
| No NeRF results | Say so honestly; show the notebook and explain the Colab constraint |
| Laptop problem | PDFs + recording from the USB stick |

## Likely questions (prepare a 30-second answer for each)
- Why use COLMAP poses for NeRF instead of learning the poses?
- Why can't SfM recover the scale? How would you get metric measurements?
- Why does low reprojection error not prove accuracy? (12-image experiment, planar pair)
- What is the difference between Nerfacto and the original NeRF?
- Why is dense MVS not run locally?
- How would you evaluate geometry on a real object? (scan, calibrated object, known dimensions)
