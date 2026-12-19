# Reference results — synthetic dataset (development environment, 2026-12-13)
Machine: Linux-6.18.44-fc-v1607-x86_64-with-glibc2.39, Python 3.13.18
All values below come from runs on this machine; regenerate after each new run.

## Reconstruction jobs
| job | state | input | accepted | registered | ratio | points | reproj_px | track_len | sfm_time_s | peak_mb | mesh_tris | holes_edges | rot_err_deg | pts_within_1pct | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261213-210900_synthetic_demo | done | 24 | 24 | 24 | 1.0 | 4526 | 0.2879 | 4.314 | 11.19 | 708.3 | 18842 | 136 | 0.0605 | 0.9951 | – |

## Experiment: n_images
| dataset | setting | n_images | success | n_registered | registration_ratio | n_points3D | reproj_error_px | time_s | peak_rss_mb | rot_err_deg_mean | pts_within_1pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | 4 | 4 | False | 0 | 0.0 | 0 | – | – | – | – | – |
| synthetic | 6 | 6 | False | 0 | 0.0 | 0 | – | – | – | – | – |
| synthetic | 8 | 8 | False | 0 | 0.0 | 0 | – | – | – | – | – |
| synthetic | 12 | 12 | True | 3 | 0.25 | 237 | 0.202 | 4.51 | 499.6 | 0.545 | 0.0084 |
| synthetic | 16 | 16 | True | 16 | 1.0 | 2988 | 0.2366 | 6.46 | 499.4 | 0.0806 | 0.9977 |
| synthetic | 20 | 20 | True | 20 | 1.0 | 3150 | 0.2752 | 9.07 | 500.3 | 0.076 | 0.9943 |
| synthetic | 24 | 24 | True | 24 | 1.0 | 4613 | 0.2869 | 11.76 | 500.6 | 0.0672 | 0.9944 |

## Experiment: resolution
| dataset | setting | n_images | success | n_registered | registration_ratio | n_points3D | reproj_error_px | time_s | peak_rss_mb | rot_err_deg_mean | pts_within_1pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | max_image_size=640 | 24 | True | 24 | 1.0 | 2838 | 0.362 | 6.35 | 280.5 | 0.0597 | 0.9887 |
| synthetic | max_image_size=1024 | 24 | True | 24 | 1.0 | 4618 | 0.2874 | 11.65 | 500.3 | 0.0676 | 0.995 |
| synthetic | max_image_size=1600 | 24 | True | 24 | 1.0 | 4608 | 0.2864 | 11.68 | 500.5 | 0.0652 | 0.9952 |

## Experiment: matcher
| dataset | setting | n_images | success | n_registered | registration_ratio | n_points3D | reproj_error_px | time_s | peak_rss_mb | rot_err_deg_mean | pts_within_1pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | exhaustive | 24 | True | 24 | 1.0 | 4605 | 0.2866 | 11.89 | 500.4 | 0.0669 | 0.9948 |
| synthetic | sequential | 24 | True | 12 | 0.5 | 944 | 0.4034 | 8.87 | 500.4 | 0.046 | 0.9831 |

![exp_n_images_synthetic](figures/exp_n_images_synthetic.png)

## Neural rendering (Nerfacto, Colab)
_none_

PSNR/SSIM/LPIPS are computed on held-out views and measure image quality, not geometric accuracy.
