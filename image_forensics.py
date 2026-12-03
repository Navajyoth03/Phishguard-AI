#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PHISHGUARD - IMAGE FORENSICS & MANIPULATION ENGINE
===================================================
Physics-calibrated multi-signal engine for detecting:
  1. Localized Tampering, Splicing, Background Swaps & Inpainting (CASIA-style edits)
  2. Fully AI-Generated Images (Stable Diffusion, Midjourney, DALL-E, Flux)

Forensic signals (calibrated to avoid false alarms on blurry or sharp camera shots):
  - Texture-normalized Multi-Quality Error Level Analysis (ELA Q=90 & Q=95)
  - Native-resolution edge-masked Immerkær sensor PRNU & chrominance noise consistency
  - Native-resolution 8x8 JPEG Block Artifact Grid (BAG) spatial consistency
  - Hann-windowed 2D Fast Fourier Transform (FFT) upsampling lattice detection
  - Edge boundary halo consistency (bokeh-safe; does not penalize lens depth-of-field)
  - Deep metadata inspection (EXIF Hardware/Software, XMP/C2PA, PNG AI generation chunks)
"""

import os
import re
import sys
import io
import math
import zlib
import struct
import base64
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ExifTags

# Force UTF-8 on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


def _sigmoid(x: float) -> float:
    """Numerically stable logistic mapping into (0, 1)."""
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


def _get_native_arrays(image: Image.Image, max_dim: int = 1024):
    """
    Extract native pixel arrays without bicubic resampling so micro-noise
    and 8x8 JPEG block phases remain intact. Crops at PIL level BEFORE
    converting to float32 to prevent RAM spikes on 12MP-48MP phone photos.
    """
    rgb_img = image.convert('RGB')
    W, H = rgb_img.size

    if max(H, W) > max_dim:
        ch, cw = min(H, max_dim), min(W, max_dim)
        y0 = ((H - ch) // 2 // 8) * 8
        x0 = ((W - cw) // 2 // 8) * 8
        crop_img = rgb_img.crop((x0, y0, x0 + cw, y0 + ch))
    else:
        crop_img = rgb_img

    native_rgb = np.array(crop_img, dtype=np.float32)
    native_gray = (
        0.299 * native_rgb[..., 0]
        + 0.587 * native_rgb[..., 1]
        + 0.114 * native_rgb[..., 2]
    )
    return native_rgb, native_gray


def compute_ela(image: Image.Image, quality: int = 90, scale: int = 15):
    """
    Memory-safe Texture-Normalized Multi-Quality Error Level Analysis (ELA).
    Resaves image at Q=90 and Q=95 and evaluates tiles incrementally so even
    12MP-48MP camera photos run in <40MB RAM and produce compact ~180KB heatmaps.
    """
    orig_rgb = image.convert('RGB')
    W, H = orig_rgb.size

    # Standard Q=90 ELA
    buf90 = io.BytesIO()
    orig_rgb.save(buf90, format='JPEG', quality=quality)
    buf90.seek(0)
    resaved90 = Image.open(buf90)
    diff = ImageChops.difference(orig_rgb, resaved90)
    resaved90.close()
    buf90.close()

    # Secondary Q=95 ELA
    buf95 = io.BytesIO()
    orig_rgb.save(buf95, format='JPEG', quality=95)
    buf95.seek(0)
    resaved95 = Image.open(buf95)
    diff95 = ImageChops.difference(orig_rgb, resaved95)
    resaved95.close()
    buf95.close()

    # Tertiary Q=75 JPEG Ghost ELA (exposes Q=65..80 splices and smoothed inpainting hidden at Q=90)
    buf75 = io.BytesIO()
    orig_rgb.save(buf75, format='JPEG', quality=75)
    buf75.seek(0)
    resaved75 = Image.open(buf75)
    diff75 = ImageChops.difference(orig_rgb, resaved75)
    resaved75.close()
    buf75.close()

    # Build compact thumbnail for stats summary + base64 PNG UI heatmap (avoids 45MB JSON!)
    thumb_diff = diff.copy()
    thumb_diff.thumbnail((640, 640), Image.Resampling.BILINEAR)
    gray_diff_thumb = np.mean(np.array(thumb_diff, dtype=np.float32), axis=2)

    ela_mean = float(np.mean(gray_diff_thumb))
    ela_std = float(np.std(gray_diff_thumb))
    ela_max = float(np.max(gray_diff_thumb))

    # Spatial tile grid processed tile-by-tile (6x6 on <280px thumbnails so tiles contain >=4x4 JPEG MCUs)
    grid = 6 if min(W, H) < 280 else 8
    th, tw = max(16, H // grid), max(16, W // grid)
    rows_n, cols_n = max(1, H // th), max(1, W // tw)
    norm90_list, norm95_list, norm75_list = [], [], []
    center_norms, bg_norms = [], []

    for r in range(rows_n):
        for c in range(cols_n):
            box = (c * tw, r * th, (c + 1) * tw, (r + 1) * th)
            # Downsample oversized tile (>320px) for fast local gradient estimation
            t_orig = orig_rgb.crop(box)
            t_d90 = diff.crop(box)
            t_d95 = diff95.crop(box)
            t_d75 = diff75.crop(box)
            if max(tw, th) > 320:
                t_orig.thumbnail((256, 256), Image.Resampling.BILINEAR)
                t_d90.thumbnail((256, 256), Image.Resampling.BILINEAR)
                t_d95.thumbnail((256, 256), Image.Resampling.BILINEAR)
                t_d75.thumbnail((256, 256), Image.Resampling.BILINEAR)

            p_gray = np.array(t_orig.convert('L'), dtype=np.float32)
            if p_gray.size < 64:
                continue
            lum = float(np.mean(p_gray))
            if lum < 12.0 or lum > 244.0:
                continue

            gx = np.abs(np.diff(p_gray, axis=1, prepend=p_gray[:, :1]))
            gy = np.abs(np.diff(p_gray, axis=0, prepend=p_gray[:1, :]))
            t_grad = float(np.mean(gx + gy))

            t_ela90 = float(np.mean(np.array(t_d90, dtype=np.float32)))
            t_ela95 = float(np.mean(np.array(t_d95, dtype=np.float32)))
            t_ela75 = float(np.mean(np.array(t_d75, dtype=np.float32)))
            denom = (t_grad ** 0.65) + 2.5
            n90 = t_ela90 / denom
            n95 = t_ela95 / denom
            n75 = t_ela75 / denom
            norm90_list.append(n90)
            norm95_list.append(n95)
            norm75_list.append(n75)

            if 1 <= r <= rows_n - 2 and 1 <= c <= cols_n - 2:
                center_norms.append(n90)
            else:
                bg_norms.append(n90)

    del diff, diff95, diff75

    if len(norm90_list) >= 6:
        a90 = np.array(norm90_list, dtype=np.float32)
        med90 = float(np.median(a90))
        mad90 = float(np.median(np.abs(a90 - med90)))
        p92_90 = float(np.percentile(a90, 92))
        tile_disparity_ratio = max(1.0, float(p92_90 / max(med90, 0.08)))
        ela_z = float((np.max(a90) - med90) / max(1.4826 * mad90, 0.14 * med90, 0.05))

        a95 = np.array(norm95_list, dtype=np.float32)
        med95 = float(np.median(a95))
        mad95 = float(np.median(np.abs(a95 - med95)))
        ela95_z = float((np.max(a95) - med95) / max(1.4826 * mad95, 0.14 * med95, 0.04))

        a75 = np.array(norm75_list, dtype=np.float32)
        med75 = float(np.median(a75))
        mad75 = float(np.median(np.abs(a75 - med75)))
        ela75_z = float((np.max(a75) - med75) / max(1.4826 * mad75, 0.14 * med75, 0.05))
    else:
        tile_disparity_ratio = 1.0
        ela_z = 0.0
        ela95_z = 0.0
        ela75_z = 0.0

    if center_norms and bg_norms:
        c_n = float(np.mean(center_norms))
        b_n = float(np.mean(bg_norms))
        subject_bg_disparity = float(abs(c_n - b_n) / max(min(c_n, b_n), 0.08))
    else:
        subject_bg_disparity = 0.0

    # Visual amplified heatmap (compact 640px max side)
    extrema = thumb_diff.getextrema()
    max_diff = max([ex[1] for ex in extrema]) if extrema else 1
    scale_factor = (255.0 / max_diff) if max_diff > 0 else 1.0
    scale_factor = min(scale_factor, float(scale))

    enhancer = ImageEnhance.Brightness(thumb_diff)
    heatmap_img = enhancer.enhance(scale_factor)

    h_buf = io.BytesIO()
    heatmap_img.save(h_buf, format='JPEG', quality=82)
    h_b64 = f"data:image/jpeg;base64,{base64.b64encode(h_buf.getvalue()).decode('ascii')}"

    stats = {
        'mean_error': round(ela_mean, 3),
        'std_error': round(ela_std, 3),
        'max_error': round(ela_max, 1),
        'tile_disparity_ratio': round(tile_disparity_ratio, 3),
        'subject_bg_disparity': round(subject_bg_disparity, 3),
        'ela_z': round(max(ela_z, ela95_z), 2),
        'ela_ghost_z': round(ela75_z, 2)
    }

    return stats, h_b64, gray_diff_thumb, heatmap_img


def compute_fft_spectral(gray_img: np.ndarray):
    """
    Hann-windowed 2D Fast Fourier Transform (FFT) spectral lattice & power analysis
    on unresized native pixels to prevent bicubic resampling artifacts and edge
    wrap-around DC streaks.
    """
    H, W = gray_img.shape
    if H < 32 or W < 32:
        return {
            'high_energy_ratio': 0.05,
            'azimuthal_variance': 0.0,
            'spectral_flatness': 0.5,
            'peak_ratio': 1.0
        }

    # Native 512x512 central patch (never warped by non-uniform scaling)
    ch, cw = min(H, 512), min(W, 512)
    y0, x0 = (H - ch) // 2, (W - cw) // 2
    patch = gray_img[y0:y0 + ch, x0:x0 + cw]

    window = np.outer(np.hanning(ch), np.hanning(cw))
    zm = (patch - np.mean(patch)) * window
    fft = np.fft.fftshift(np.fft.fft2(zm))
    mag = np.abs(fft)

    center_y, center_x = ch // 2, cw // 2
    y, x = np.ogrid[:ch, :cw]
    dist = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

    low_mask = (dist > 3) & (dist <= min(ch, cw) // 10)
    high_mask = (dist > min(ch, cw) // 6) & (dist <= min(ch, cw) // 2)
    # Exclude narrow +-4px cardinal axes (natural horizontal/vertical edges in scenes)
    axis_mask = (np.abs(x - center_x) > 4) & (np.abs(y - center_y) > 4)
    clean_high = high_mask & axis_mask

    low_energy = float(np.mean(mag[low_mask])) if np.any(low_mask) else 1.0
    high_energy = float(np.mean(mag[clean_high])) if np.any(clean_high) else 0.0
    high_energy_ratio = float(high_energy / max(low_energy, 1e-4))

    angles = np.arctan2(y - center_y, x - center_x)
    sector_energies = []
    for s in range(12):
        a1 = -np.pi + s * (2 * np.pi / 12)
        a2 = -np.pi + (s + 1) * (2 * np.pi / 12)
        sec_mask = clean_high & (angles >= a1) & (angles < a2)
        if np.any(sec_mask):
            sector_energies.append(float(np.mean(mag[sec_mask])))

    azimuthal_var = float(np.std(sector_energies) / max(np.mean(sector_energies), 1e-4)) if sector_energies else 0.0

    hf_vals = mag[clean_high]
    if hf_vals.size > 100:
        p99 = float(np.percentile(hf_vals, 99.95))
        p95 = float(np.percentile(hf_vals, 95.0))
        peak_ratio = float(p99 / max(p95, 1e-4))
        log_mean = np.mean(np.log(hf_vals + 1e-8))
        spectral_flatness = float(np.exp(log_mean) / max(float(np.mean(hf_vals)), 1e-8))
    else:
        peak_ratio = 1.0
        spectral_flatness = 0.5

    return {
        'high_energy_ratio': round(high_energy_ratio, 5),
        'azimuthal_variance': round(azimuthal_var, 4),
        'spectral_flatness': round(spectral_flatness, 4),
        'peak_ratio': round(peak_ratio, 2)
    }


def compute_laplacian_gradients(gray_img: np.ndarray):
    """
    Computes discrete 2D Laplacian sharpness and edge-halo seam disparity.
    Measures localized sharpening/ringing halo consistency around strong edges
    rather than comparing center vs border sharpness, so authentic portraits with
    natural optical bokeh (blurred background) are NOT misclassified as spliced.
    """
    H, W = gray_img.shape
    if H < 32 or W < 32:
        return {'overall_sharpness': 0.0, 'edge_disparity': 1.0, 'edge_p95': 0.0}

    lap = (
        gray_img[1:-1, 2:] + gray_img[1:-1, :-2]
        + gray_img[2:, 1:-1] + gray_img[:-2, 1:-1]
        - 4.0 * gray_img[1:-1, 1:-1]
    )
    overall_var = float(lap.var())

    gx = np.abs(gray_img[1:-1, 2:] - gray_img[1:-1, :-2]) * 0.5
    gy = np.abs(gray_img[2:, 1:-1] - gray_img[:-2, 1:-1]) * 0.5
    grad = gx + gy
    edge_p95 = float(np.percentile(grad, 95))

    grid = 6
    bH, bW = lap.shape[0] // grid, lap.shape[1] // grid
    halo_ratios = []
    if bH >= 8 and bW >= 8:
        for r in range(grid):
            for c in range(grid):
                slap = np.abs(lap[r * bH:(r + 1) * bH, c * bW:(c + 1) * bW])
                sgrad = grad[r * bH:(r + 1) * bH, c * bW:(c + 1) * bW]
                edges = sgrad > 14.0
                if np.sum(edges) < 60:
                    continue
                halo_ratios.append(float(np.mean(slap[edges]) / max(float(np.mean(sgrad[edges])), 2.0)))

    if len(halo_ratios) >= 4:
        harr = np.array(halo_ratios, dtype=np.float32)
        edge_disparity = max(1.0, float(np.percentile(harr, 90) / max(float(np.median(harr)), 0.15)))
    else:
        edge_disparity = 1.0

    return {
        'overall_sharpness': round(overall_var, 2),
        'edge_disparity': round(edge_disparity, 3),
        'edge_p95': round(edge_p95, 2)
    }


def compute_noise_residual(gray_img: np.ndarray, rgb_img: np.ndarray = None):
    """
    Edge-masked Immerkær 3x3 PRNU sensor noise estimator.
    Evaluates micro-noise exclusively in smooth, unclipped interior patches
    (excluding sharp edges, hair, and textures) so high-clarity sharp photos
    and low-clarity blurry photos remain consistent, while localized AI-smoothed
    or spliced donor regions reveal noise voids/mismatches.
    """
    H, W = gray_img.shape
    if H < 64 or W < 64:
        return {
            'noise_std': 0.0,
            'noise_disparity': 1.0,
            'noise_dev_z': 0.0,
            'noise_void_ratio': 1.0,
            'chroma_disparity': 1.0
        }

    imm = (
        gray_img[:-2, :-2] - 2.0 * gray_img[:-2, 1:-1] + gray_img[:-2, 2:]
        - 2.0 * gray_img[1:-1, :-2] + 4.0 * gray_img[1:-1, 1:-1] - 2.0 * gray_img[1:-1, 2:]
        + gray_img[2:, :-2] - 2.0 * gray_img[2:, 1:-1] + gray_img[2:, 2:]
    ) / 6.0

    if rgb_img is not None and rgb_img.shape[:2] == (H, W):
        # Step-2 chroma difference survives JPEG 4:2:0 2x2 chroma subsampling
        H2, W2 = (H // 2) * 2, (W // 2) * 2
        rg = rgb_img[:H2, :W2, 0] - rgb_img[:H2, :W2, 1]
        rg_ds = 0.25 * (rg[0::2, 0::2] + rg[0::2, 1::2] + rg[1::2, 0::2] + rg[1::2, 1::2]) if (H2 >= 8 and W2 >= 8) else rg
        if rg_ds.shape[0] >= 4 and rg_ds.shape[1] >= 4:
            imm_c_ds = (
                rg_ds[:-2, :-2] - 2.0 * rg_ds[:-2, 1:-1] + rg_ds[:-2, 2:]
                - 2.0 * rg_ds[1:-1, :-2] + 4.0 * rg_ds[1:-1, 1:-1] - 2.0 * rg_ds[1:-1, 2:]
                + rg_ds[2:, :-2] - 2.0 * rg_ds[2:, 1:-1] + rg_ds[2:, 2:]
            ) / 6.0
            # Upsample back to pixel grid by nearest neighbor so coordinates align cleanly with `imm`
            imm_c = np.repeat(np.repeat(imm_c_ds, 2, axis=0), 2, axis=1)
            # Pad or trim to match imm shape (H-2, W-2)
            ih, iw = imm.shape
            imm_c = np.pad(imm_c, ((0, max(0, ih - imm_c.shape[0])), (0, max(0, iw - imm_c.shape[1]))), mode='edge')[:ih, :iw]
        else:
            imm_c = imm
    else:
        imm_c = imm

    gx = np.abs(gray_img[1:-1, 2:] - gray_img[1:-1, :-2]) * 0.5
    gy = np.abs(gray_img[2:, 1:-1] - gray_img[:-2, 1:-1]) * 0.5
    grad = gx + gy
    lum = gray_img[1:-1, 1:-1]

    grid = 8
    bH, bW = max(16, imm.shape[0] // grid), max(16, imm.shape[1] // grid)
    r_n, c_n = max(1, imm.shape[0] // bH), max(1, imm.shape[1] // bW)
    block_sigmas, block_csigmas = [], []

    for r in range(r_n):
        for c in range(c_n):
            y0, y1 = r * bH, (r + 1) * bH
            x0, x1 = c * bW, (c + 1) * bW
            s_imm = imm[y0:y1, x0:x1]
            s_imm_c = imm_c[y0:y1, x0:x1]
            s_grad = grad[y0:y1, x0:x1]
            s_lum = lum[y0:y1, x0:x1]

            smooth = (s_lum > 18.0) & (s_lum < 238.0) & (s_grad <= 3.5)
            if np.sum(smooth) < 60:
                continue
            vals = s_imm[smooth]
            med = float(np.median(vals))
            sigma = float(np.median(np.abs(vals - med))) * 1.4826

            cvals = s_imm_c[smooth]
            cmed = float(np.median(cvals))
            csigma = float(np.median(np.abs(cvals - cmed))) * 1.4826

            block_sigmas.append(sigma)
            block_csigmas.append(csigma)

    if len(block_sigmas) < 6:
        return {
            'noise_std': 0.0,
            'noise_disparity': 1.0,
            'noise_dev_z': 0.0,
            'noise_dev_z2': 0.0,
            'noise_void_ratio': 1.0,
            'chroma_disparity': 1.0,
            'chroma_luma_z': 0.0,
            'chroma_luma_z2': 0.0
        }

    arr = np.array(block_sigmas, dtype=np.float32)
    med_s = float(np.median(arr))
    mad_s = float(np.median(np.abs(arr - med_s))) * 1.4826

    if med_s < 0.22:
        return {
            'noise_std': round(med_s, 3),
            'noise_disparity': 1.0,
            'noise_dev_z': 0.0,
            'noise_dev_z2': 0.0,
            'noise_void_ratio': 1.0,
            'chroma_disparity': 1.0,
            'chroma_luma_z': 0.0,
            'chroma_luma_z2': 0.0
        }

    p92 = float(np.percentile(arr, 92))
    p08 = float(np.percentile(arr, 8))
    noise_disparity = max(1.0, float(p92 / max(p08, 0.12)))
    mad_floor = max(mad_s, 0.15 * med_s, 0.08)
    nz_sorted = np.sort(np.abs(arr - med_s) / mad_floor)[::-1]
    noise_dev_z = float(nz_sorted[0])
    noise_dev_z2 = float(nz_sorted[1]) if len(nz_sorted) >= 2 else noise_dev_z

    if med_s >= 0.42:
        min_s = float(np.min(arr))
        noise_void_ratio = max(1.0, float(med_s / max(min_s, 0.08)))
    else:
        noise_void_ratio = 1.0

    carr = np.array(block_csigmas, dtype=np.float32)
    cmed_s = float(np.median(carr))
    chroma_disparity = (
        max(1.0, float(np.percentile(carr, 92) / max(float(np.percentile(carr, 8)), 0.12)))
        if cmed_s >= 0.28 else 1.0
    )
    if cmed_s >= 0.14:
        # Per-block Chroma-to-Luma noise coupling ratio: stable across real camera regions, shifts on AI edits
        cl_ratios = carr / np.maximum(arr, 0.20)
        cl_med = float(np.median(cl_ratios))
        cl_mad = float(np.median(np.abs(cl_ratios - cl_med))) * 1.4826
        cl_sorted = np.sort(np.abs(cl_ratios - cl_med) / max(cl_mad, 0.22 * cl_med, 0.10))[::-1]
        chroma_luma_z = float(cl_sorted[0])
        chroma_luma_z2 = float(cl_sorted[1]) if len(cl_sorted) >= 2 else chroma_luma_z
    else:
        chroma_luma_z = 0.0
        chroma_luma_z2 = 0.0

    return {
        'noise_std': round(med_s, 3),
        'noise_disparity': round(noise_disparity, 3),
        'noise_dev_z': round(noise_dev_z, 2),
        'noise_dev_z2': round(noise_dev_z2, 2),
        'noise_void_ratio': round(noise_void_ratio, 2),
        'chroma_disparity': round(chroma_disparity, 3),
        'chroma_luma_z': round(chroma_luma_z, 2),
        'chroma_luma_z2': round(chroma_luma_z2, 2)
    }


def compute_bag_consistency(gray_img: np.ndarray):
    """
    8x8 JPEG Block Artifact Grid (BAG) Consistency.
    Measures 8-pixel JPEG quantization grid alignment across spatial tiles to
    corroborate localized splicing or AI inpainting within JPEG photos.
    """
    H, W = gray_img.shape
    if H < 64 or W < 64:
        return {'bag_strength': 0.0, 'bag_disparity': 0.0}

    dx = np.clip(np.abs(np.diff(gray_img, axis=1)), 0.0, 6.0)
    dy = np.clip(np.abs(np.diff(gray_img, axis=0)), 0.0, 6.0)

    grid = 6
    th, tw = (H // grid // 8) * 8, (W // grid // 8) * 8
    if th < 24 or tw < 24:
        return {'bag_strength': 0.0, 'bag_disparity': 0.0}

    tile_bags = []
    for r in range(grid):
        for c in range(grid):
            y0, y1 = r * th, (r + 1) * th
            x0, x1 = c * tw, (c + 1) * tw
            sub_dx = dx[y0:y1, x0:x1 - 1]
            sub_dy = dy[y0:y1 - 1, x0:x1]
            bx_cols = np.arange(7, sub_dx.shape[1], 8)
            ix_cols = np.arange(3, sub_dx.shape[1], 8)
            by_rows = np.arange(7, sub_dy.shape[0], 8)
            iy_rows = np.arange(3, sub_dy.shape[0], 8)
            if len(bx_cols) == 0 or len(ix_cols) == 0:
                continue
            bx_m = float(np.mean(sub_dx[:, bx_cols]))
            ix_m = float(np.mean(sub_dx[:, ix_cols]))
            by_m = float(np.mean(sub_dy[by_rows, :]))
            iy_m = float(np.mean(sub_dy[iy_rows, :]))
            if 0.5 * (ix_m + iy_m) < 0.35:
                continue
            rx = max(0.0, (bx_m - ix_m) / (ix_m + 0.5))
            ry = max(0.0, (by_m - iy_m) / (iy_m + 0.5))
            tile_bags.append(0.5 * (rx + ry))

    if len(tile_bags) < 6:
        return {'bag_strength': 0.0, 'bag_disparity': 0.0}

    arr = np.array(tile_bags, dtype=np.float32)
    med = float(np.median(arr))
    if med < 0.22:
        return {'bag_strength': round(med, 3), 'bag_disparity': 0.0}

    p08 = float(np.percentile(arr, 8))
    p92 = float(np.percentile(arr, 92))
    abs_diff = max(max(0.0, med - p08), max(0.0, p92 - med))
    if abs_diff < 0.20:
        return {'bag_strength': round(med, 3), 'bag_disparity': 0.0}

    return {
        'bag_strength': round(med, 3),
        'bag_disparity': round(float(abs_diff / max(med, 0.15)), 3)
    }


def _extract_container_metadata_blobs(raw_bytes: bytes) -> list:
    """
    Safely extracts metadata segments (JPEG APP1..APP15 / COM / JUMBF C2PA,
    PNG tEXt / zTXt / iTXt / caBX / eXIf, WebP EXIF/XMP) without reading
    raw compressed pixel streams (prevents false-positive matches in pixel data).
    """
    blobs = []
    if not raw_bytes or len(raw_bytes) < 12:
        return blobs

    # 1. JPEG APP segments (0xFFE0..0xFFEF, 0xFFFE COM) prior to 0xFFDA SOS
    if raw_bytes[:2] == b'\xff\xd8':
        pos = 2
        n = len(raw_bytes)
        while pos + 4 <= n:
            if raw_bytes[pos] != 0xFF:
                pos += 1
                continue
            marker = raw_bytes[pos + 1]
            # Standalone markers (SOI/EOI/RST)
            if marker == 0xD9 or marker == 0xDA:  # EOI or SOS (pixel entropy starts here)
                break
            if 0xD0 <= marker <= 0xD7 or marker == 0x00 or marker == 0xFF:
                pos += 2
                continue
            seg_len = struct.unpack('>H', raw_bytes[pos + 2:pos + 4])[0]
            if seg_len < 2 or pos + 2 + seg_len > n:
                break
            if (0xE0 <= marker <= 0xEF) or marker == 0xFE:
                blobs.append((f"APP{marker - 0xE0}" if marker != 0xFE else "COM", raw_bytes[pos + 4:pos + 2 + seg_len]))
            pos += 2 + seg_len

    # 2. PNG chunks (skip IDAT compressed pixels)
    elif raw_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        pos = 8
        n = len(raw_bytes)
        while pos + 12 <= n:
            c_len = struct.unpack('>I', raw_bytes[pos:pos + 4])[0]
            c_type = raw_bytes[pos + 4:pos + 8].decode('latin1', errors='ignore')
            data_start = pos + 8
            data_end = data_start + c_len
            if data_end + 4 > n:
                break
            if c_type == 'IEND':
                break
            if c_type in ('tEXt', 'iTXt', 'zTXt', 'caBX', 'eXIf'):
                chunk_data = raw_bytes[data_start:data_end]
                if c_type == 'zTXt' and b'\x00' in chunk_data:
                    try:
                        sep = chunk_data.index(b'\x00')
                        decomp = zlib.decompress(chunk_data[sep + 2:])
                        chunk_data = chunk_data[:sep + 1] + decomp
                    except Exception:
                        pass
                blobs.append((c_type, chunk_data))
            pos = data_end + 4

    # 3. RIFF WebP chunks (skip VP8/VP8L pixel bitstream)
    elif raw_bytes[:4] == b'RIFF' and raw_bytes[8:12] == b'WEBP':
        pos = 12
        n = len(raw_bytes)
        while pos + 8 <= n:
            c_id = raw_bytes[pos:pos + 4].decode('latin1', errors='ignore')
            c_len = struct.unpack('<I', raw_bytes[pos + 4:pos + 8])[0]
            data_end = min(n, pos + 8 + c_len)
            if c_id in ('EXIF', 'XMP '):
                blobs.append((c_id.strip(), raw_bytes[pos + 8:data_end]))
            pos = data_end + (c_len % 2)

    return blobs


def parse_metadata(image: Image.Image, raw_bytes: bytes = None):
    """
    Inspects EXIF tags, PNG text chunks, binary JPEG APP11/PNG caBX C2PA JUMBF
    Content Credentials, and XMP provenance assertions.
    Distinguishes authentic camera capture C2PA & standard photography exports
    (e.g. Lightroom crops) from explicit AI generation / manipulation tags.
    """
    flags = []
    soft_notes = []
    software_tag = None
    has_camera_hardware = False
    c2pa_present = False

    ai_strong_cues = [
        'stable diffusion', 'midjourney', 'dall-e', 'dall·e',
        'comfyui', 'adobe firefly', 'generative fill', 'generative expand',
        'trainedalgorithmicmedia', 'compositewithtrainedalgorithmicmedia',
        'made with google ai', 'magic editor',
        'openai', 'chatgpt', 'gpt-4o', 'google imagen', 'imagen 3', 'imagen 2',
        'anthropic', 'claude ai', 'faceapp', 'remini', 'invokeai', 'automatic1111'
    ]
    ai_regex_cues = [
        ('flux', re.compile(r'\b(?:black forest labs|flux[\.\-_ ]?(?:1|dev|pro|schnell))\b')),
        ('reimagine', re.compile(r'\b(?:google\s+reimagine|magic\s+reimagine)\b')),
    ]
    editor_soft_cues = [
        'photoshop', 'lightroom', 'gimp', 'snapseed', 'picsart', 'canva', 'facetune'
    ]

    def _find_ai_cue(text_lower: str):
        for cue in ai_strong_cues:
            if cue in text_lower:
                return cue
        for label, pat in ai_regex_cues:
            if pat.search(text_lower):
                return label
        return None

    try:
        exif = image.getexif()
        if exif:
            for tag_id, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id)).lower()
                val_str = str(value).lower()

                if tag_name in ['make', 'model', 'lensmodel', 'exposuretime', 'fnumber']:
                    has_camera_hardware = True

                if tag_name in ['software', 'processingsoftware', 'imagedescription', 'artist']:
                    if tag_name in ['software', 'processingsoftware']:
                        software_tag = str(value)
                    matched_ai = _find_ai_cue(val_str)
                    if matched_ai:
                        flags.append(f"AI generation / edit signature in EXIF ({tag_name}): '{str(value)[:80]}'")
                    else:
                        for cue in editor_soft_cues:
                            if cue in val_str:
                                soft_notes.append(f"Post-processing software tag in EXIF: '{str(value)[:60]}'")
                                break
    except Exception:
        pass

    # Check PIL PNG/XMP info dict
    try:
        info = getattr(image, 'info', {}) or {}
        for k, v in info.items():
            k_l = str(k).lower()
            v_str = v.decode('utf-8', errors='ignore') if isinstance(v, (bytes, bytearray)) else str(v)
            v_l = v_str.lower()
            if k_l in ['parameters', 'prompt', 'workflow'] and len(v_l) > 8:
                flags.append(f"Embedded AI generation prompt/workflow detected in image metadata ('{k}')")
                continue
            matched_ai = _find_ai_cue(v_l)
            if matched_ai:
                flags.append(f"AI provenance tag ('{matched_ai}') detected in embedded metadata")
            else:
                for cue in editor_soft_cues:
                    if cue in v_l:
                        soft_notes.append(f"Editing software tag ('{cue}') detected in image metadata")
                        break
    except Exception:
        pass

    # Binary C2PA / JUMBF / XMP container inspection (APP11 JUMBF, PNG caBX, WebP XMP)
    if raw_bytes is None:
        img_path = getattr(image, 'filename', None)
        if img_path and os.path.isfile(img_path):
            try:
                with open(img_path, 'rb') as fp:
                    raw_bytes = fp.read(2 * 1024 * 1024)
            except Exception:
                raw_bytes = None

    if raw_bytes:
        for seg_name, blob in _extract_container_metadata_blobs(raw_bytes):
            txt = blob.decode('utf-8', errors='ignore').lower()
            is_c2pa_box = ('c2pa' in txt or 'jumb' in txt or seg_name == 'caBX')
            if is_c2pa_box:
                c2pa_present = True

            matched_ai = _find_ai_cue(txt)
            if matched_ai:
                if is_c2pa_box:
                    flags.append(f"C2PA Content Credentials indicate AI / edited provenance ('{matched_ai}' in {seg_name})")
                else:
                    flags.append(f"AI provenance assertion ('{matched_ai}') detected in {seg_name} container")
            elif is_c2pa_box and 'digitalcapture' not in txt and (
                'algorithmic' in txt or 'ai_generated' in txt or 'generative' in txt
                or (('edited' in txt or 'created' in txt) and not any(c in txt for c in [
                    'lightroom', 'photoshop', 'snapseed', 'gimp', 'capture one', 'darktable',
                    'nikon', 'canon', 'sony', 'leica', 'fujifilm', 'apple', 'pixel'
                ]))
            ):
                flags.append(f"C2PA Content Credentials indicate synthetic/edited origin ({seg_name})")
            else:
                matched_soft = [cue for cue in editor_soft_cues if cue in txt]
                if matched_soft:
                    soft_notes.append(f"Editing software tag ('{matched_soft[0]}') in {seg_name}")

    # Deduplicate flags & soft notes preserving order
    unique_flags = list(dict.fromkeys(flags))[:3]
    unique_soft = list(dict.fromkeys(soft_notes))[:2]

    return {
        'software': software_tag,
        'has_camera_hardware': has_camera_hardware,
        'c2pa_present': c2pa_present,
        'flags': unique_flags,
        'soft_notes': unique_soft
    }


def analyze_image_forensics(image: Image.Image, filename: str = "image.png", raw_bytes: bytes = None) -> dict:
    """
    Full multi-signal forensic inspection of a standalone image.
    Returns graduated, physics-calibrated risk probabilities (never snapping
    photos rigidly to 8% or 96% unless corroborated by multiple signals).
    """
    W_orig, H_orig = image.size
    native_rgb, native_gray = _get_native_arrays(image)

    # 1. Texture-normalized Multi-Quality ELA (also produces heatmap)
    ela_stats, ela_heatmap_b64, _, _ = compute_ela(image)

    # 2. Native-resolution smooth-patch PRNU & chroma-luma noise consistency
    noise_stats = compute_noise_residual(native_gray, native_rgb)

    # 3. Native-resolution 8x8 JPEG Block Artifact Grid (BAG) consistency
    bag_stats = compute_bag_consistency(native_gray)

    # 4. Native-resolution Hann-windowed 2D-FFT spectral lattice analysis
    fft_stats = compute_fft_spectral(native_gray)

    # 5. Bokeh-safe edge halo consistency
    lap_stats = compute_laplacian_gradients(native_gray)

    # 6. Deep EXIF / XMP / PNG / Binary C2PA JUMBF metadata inspection
    meta_stats = parse_metadata(image, raw_bytes=raw_bytes)

    # ── CONTINUOUS CALIBRATED SUB-SCORES [0, 1] ──
    s_ela_disp = _sigmoid((ela_stats['tile_disparity_ratio'] - 2.30) / 0.40)
    s_ela_z = _sigmoid((ela_stats['ela_z'] - 3.6) / 0.90)
    ela_ghost_z = ela_stats.get('ela_ghost_z', 0.0)
    s_ela_ghost = _sigmoid((ela_ghost_z - 3.60) / 0.55) if min(H_orig, W_orig) >= 200 else 0.05
    s_ela_subj = _sigmoid((ela_stats['subject_bg_disparity'] - 1.50) / 0.38) if ela_stats['mean_error'] > 0.7 else 0.05
    s_ela = max(0.45 * s_ela_disp + 0.55 * s_ela_z, 0.85 * s_ela_z, 0.95 * s_ela_ghost, 0.78 * s_ela_subj)

    nz_eff = 0.60 * noise_stats['noise_dev_z'] + 0.40 * noise_stats.get('noise_dev_z2', noise_stats['noise_dev_z'])
    s_noise_disp = _sigmoid((noise_stats['noise_disparity'] - 3.60) / 0.85)
    s_noise_z = _sigmoid((nz_eff - 5.20) / 1.40)
    s_noise_void = _sigmoid((noise_stats['noise_void_ratio'] - 3.20) / 0.70)
    s_chroma = _sigmoid((noise_stats['chroma_disparity'] - 2.80) / 0.60)
    s_chroma_luma = _sigmoid((noise_stats.get('chroma_luma_z', 0.0) - 4.20) / 1.00)
    s_noise_peak = max(s_noise_z, s_noise_void, s_chroma_luma)
    s_noise = max(s_noise_peak * 0.90 + 0.10 * s_noise_disp, 0.60 * s_noise_disp + 0.40 * s_chroma)

    s_bag = _sigmoid((bag_stats['bag_disparity'] - 0.90) / 0.16) if bag_stats['bag_strength'] >= 0.45 else 0.05
    s_seam = _sigmoid((lap_stats['edge_disparity'] - 2.50) / 0.40)
    s_fft_peak = _sigmoid((fft_stats['peak_ratio'] - 9.5) / 2.0)

    indicators = []
    if s_ela >= 0.55:
        ela_z_disp = max(ela_stats['ela_z'], ela_stats.get('ela_ghost_z', 0.0))
        indicators.append(
            f"Localized ELA compression disparity ({ela_stats['tile_disparity_ratio']:.2f}x, z={ela_z_disp:.1f}): "
            f"Region shows distinct JPEG compression history consistent with splicing or editing."
        )
    if s_chroma_luma >= 0.40 and noise_stats.get('noise_void_ratio', 1.0) >= 2.0:
        indicators.append(
            f"Chroma-to-luma micro-noise decoupling (z={noise_stats.get('chroma_luma_z', 0.0):.1f}): "
            f"Color noise diverges from camera sensor luminance floor."
        )
    elif s_chroma_luma >= 0.60:
        indicators.append(
            f"Chroma-to-luma micro-noise decoupling (z={noise_stats.get('chroma_luma_z', 0.0):.1f}): "
            f"Color noise differs from camera sensor luminance floor."
        )
    if s_noise >= 0.65:
        indicators.append(
            f"Sensor PRNU noise variation (disparity {noise_stats['noise_disparity']:.2f}x, "
            f"void={noise_stats['noise_void_ratio']:.1f}x): Uneven grain distribution across regions."
        )
    if s_bag >= 0.65:
        indicators.append(
            f"8x8 JPEG block artifact grid disruption (strength {bag_stats['bag_strength']:.2f}, "
            f"disparity {bag_stats['bag_disparity']:.2f}): Edited area breaks native JPEG block alignment."
        )
    if s_fft_peak >= 0.60:
        indicators.append(
            f"Generative spectral lattice spike in 2D-FFT (peak ratio {fft_stats['peak_ratio']:.1f}x): "
            f"Consistent with AI diffusion/GAN upsampling layers."
        )
    if s_seam >= 0.65:
        indicators.append(
            f"Edge halo disparity ({lap_stats['edge_disparity']:.2f}x): Unnatural localized sharpening or boundary seam."
        )
    if meta_stats['flags']:
        indicators.extend(meta_stats['flags'])

    # ── GRADUATED CONTINUOUS RISK FUSION ──
    # Weighted baseline — prevents single noisy bokeh/sky variance on web photos from triggering tampering alone
    base = (
        0.40 * s_ela
        + 0.18 * s_noise
        + 0.14 * s_chroma_luma
        + 0.12 * s_fft_peak
        + 0.08 * s_bag
        + 0.08 * s_seam
    )

    soft_edit_hit = 1 if meta_stats.get('soft_notes') else 0
    if soft_edit_hit and (s_ela >= 0.45 or s_noise >= 0.55 or s_chroma_luma >= 0.55):
        indicators.extend(meta_stats['soft_notes'])

    meta_hit = 1 if meta_stats['flags'] else 0
    clz_val = noise_stats.get('chroma_luma_z', 0.0)
    clz2_val = noise_stats.get('chroma_luma_z2', clz_val)
    is_webp = (getattr(image, 'format', '') or '').upper() == 'WEBP' or (
        bool(raw_bytes) and raw_bytes[:4] == b'RIFF' and raw_bytes[8:12] == b'WEBP'
    )
    is_tiny_thumb = min(H_orig, W_orig) < 160

    # Composite chroma-void signature:
    #  1) Standard composite (requires >=280px and multi-block or high-ELA corroboration so 1 bokeh/WebP tile won't false-alarm)
    #  2) Graphic/WebP/preview composite poster (>=225px with high ELA edge contrast + PRNU void + 2-block chroma mismatch)
    composite_std = (
        not is_webp
        and min(H_orig, W_orig) >= 280
        and noise_stats['noise_std'] >= 0.50
        and clz_val >= 3.80
        and (clz2_val >= 2.00 or ela_stats['max_error'] >= 13.5)
        and noise_stats['noise_dev_z'] >= 5.50
        and noise_stats['noise_void_ratio'] >= 2.00
    )
    composite_graphic_webp = (
        min(H_orig, W_orig) >= 225
        and noise_stats['noise_std'] >= 0.50
        and clz_val >= 2.85
        and clz2_val >= 2.50
        and noise_stats['noise_dev_z'] >= 4.50
        and noise_stats['noise_void_ratio'] >= 2.50
        and ela_stats['std_error'] >= 1.55
        and ela_stats['max_error'] >= 14.0
    )
    composite_chroma_void = composite_std or composite_graphic_webp
    if composite_chroma_void and not indicators:
        indicators.append(
            f"Composite chroma-to-grain discontinuity (z={clz_val:.1f}, void={noise_stats['noise_void_ratio']:.1f}x): "
            f"Flattened graphic overlay or spliced cutout detected."
        )

    # Independent tampering signals (chroma decoupling requires native non-thumbnail resolution & sensor floor or ELA)
    chroma_confirmed = composite_chroma_void or (
        s_chroma_luma >= 0.60 and (
            (not is_tiny_thumb and s_ela >= 0.35)
            or (min(H_orig, W_orig) >= 360 and noise_stats['noise_std'] >= 0.45 and clz_val >= 10.0)
        )
    )
    phys_hits = sum([
        1 if s_ela >= 0.55 else 0,
        1 if (s_noise >= 0.65 and s_ela >= 0.35 and not is_tiny_thumb) or chroma_confirmed else 0,
        1 if s_fft_peak >= 0.60 else 0,
        1 if s_seam >= 0.65 else 0,
    ])
    total_hits = phys_hits + (1 if s_bag >= 0.65 else 0) + meta_hit

    if meta_hit and (phys_hits >= 1 or s_noise >= 0.55):
        risk_score = max(base, 0.78 + 0.16 * max(s_ela, s_noise, s_fft_peak, s_chroma_luma))
    elif meta_hit:
        risk_score = max(base, 0.66)
    elif total_hits >= 3 and phys_hits >= 2:
        risk_score = max(base, 0.78 + 0.15 * min(1.0, (max(s_ela, s_noise, s_fft_peak, s_chroma_luma) - 0.55) / 0.45))
    elif (not is_tiny_thumb and s_ela >= 0.55 and (s_noise >= 0.60 or s_chroma_luma >= 0.60 or s_bag >= 0.65 or soft_edit_hit)):
        # Strong corroborated splice: JPEG ELA mismatch + physical/metadata match
        top2 = sorted([s_ela, s_noise, s_chroma_luma, s_bag], reverse=True)[:2]
        risk_score = max(base, 0.64 + 0.22 * ((sum(top2) / 2.0 - 0.55) / 0.45))
    elif composite_chroma_void:
        # Flattened composite / collage edit: strong PRNU noise void + chroma-luma decoupling
        risk_score = max(base, 0.60 + 0.22 * min(1.0, max(0.0, clz_val - 3.00) / 4.5))
    elif not is_tiny_thumb and (
        (min(H_orig, W_orig) >= 280 and ela_ghost_z >= (5.50 if is_webp else 4.20))
        or (s_ela >= 0.85 and (
            ela_stats['ela_z'] >= 4.8 or ela_stats['tile_disparity_ratio'] >= 2.4
            or s_noise >= 0.45 or s_bag >= 0.50 or soft_edit_hit
        ))
    ):
        # Extreme localized double-JPEG compression / JPEG Ghost splice
        ghost_sev = max(0.0, (ela_ghost_z - 4.20) / 3.50) if ela_ghost_z >= 4.20 else 0.0
        ela_sev = max(0.0, (s_ela - 0.85) / 0.15) if s_ela >= 0.85 else 0.0
        risk_score = max(base, 0.58 + 0.22 * min(1.0, max(ghost_sev, ela_sev)))
    elif s_fft_peak >= 0.70:
        # Clear 2D-FFT periodic generative upsampling lattice
        risk_score = max(base, 0.56 + 0.24 * ((s_fft_peak - 0.70) / 0.30))
    elif s_chroma_luma >= 0.85 and ((not is_tiny_thumb and s_ela >= 0.40) or (min(H_orig, W_orig) >= 360 and noise_stats['noise_std'] >= 0.45 and clz_val >= 12.0)):
        risk_score = max(base, 0.58 + 0.20 * ((s_chroma_luma - 0.85) / 0.15))
    else:
        # Single luminance/thumbnail variation without ELA/FFT/Meta confirmation stays <= 36% (Authentic)
        risk_score = min(base, 0.36) if (s_ela < 0.45 and s_fft_peak < 0.55 and not chroma_confirmed) else base

    if meta_stats['has_camera_hardware'] and not meta_hit and total_hits <= 1:
        risk_score *= 0.85

    # Optional Semantic Vision & Dedicated GenAI Checks (0 MB extra local RAM)
    # 1) Gemini Vision 3-class classifier (active when GEMINI_API_KEY is configured)
    # 2) Sightengine GenAI detector (active when SIGHTENGINE_API_USER & SIGHTENGINE_API_SECRET are configured)
    semantic_category = None
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            import json as _json
            import requests as _req
            _vis_img = image.convert('RGB')
            _vis_img.thumbnail((640, 640), Image.Resampling.BILINEAR)
            _vbuf = io.BytesIO()
            _vis_img.save(_vbuf, format='JPEG', quality=88)
            _vb64 = base64.b64encode(_vbuf.getvalue()).decode('ascii')
            _prompt = (
                "Analyze this image strictly as a digital forensics expert and classify it into exactly ONE category:\n"
                '- "real": Genuine, unedited single camera/smartphone photograph (including compressed Google/Instagram selfies, sports photos, natural bokeh).\n'
                '- "edited": Real photograph(s) visibly edited, photoshopped, spliced, airbrushed, face-swapped, surreal particle/smoke dispersion edited, or combined into a graphic collage poster.\n'
                '- "ai_generated": Fully synthetic image generated by AI (Gemini, Midjourney, DALL-E, ChatGPT, Flux, Stable Diffusion) or carrying a visible AI sparkle/watermark.\n'
                'Reply ONLY with JSON: {"category": "real"|"edited"|"ai_generated", "confidence": 0.0-1.0, "reason": "short sentence"}'
            )
            _payload = {
                "contents": [{
                    "parts": [
                        {"text": _prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": _vb64}}
                    ]
                }],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 220}
            }
            for _mname in ("gemini-2.5-flash", "gemini-2.0-flash"):
                _url = f"https://generativelanguage.googleapis.com/v1beta/models/{_mname}:generateContent?key={api_key}"
                _r = _req.post(_url, json=_payload, timeout=12)
                if _r.status_code == 200:
                    _cands = _r.json().get("candidates") or []
                    _parts = (_cands[0].get("content") or {}).get("parts") or [] if _cands else []
                    _raw = (_parts[0].get("text") or "").strip() if _parts else ""
                    _s = _raw.find('{')
                    _e = _raw.rfind('}')
                    if _s != -1 and _e > _s:
                        _gj = _json.loads(_raw[_s:_e + 1])
                        _g_conf = float(_gj.get('confidence', 0.0))
                        _cat = str(_gj.get('category', '')).strip().lower()
                        if _cat in ('ai_generated', 'edited') and _g_conf >= 0.70:
                            semantic_category = _cat
                            risk_score = max(risk_score, min(0.95, 0.60 + 0.35 * _g_conf))
                            if _gj.get('reason'):
                                indicators.insert(0, f"Visual AI Forensics ({_cat.replace('_', ' ').upper()}): {_gj['reason'][:140]}")
                        elif (_cat == 'real' or _gj.get('is_edited_or_ai') is False) and _g_conf >= 0.80 and total_hits == 0:
                            semantic_category = 'real'
                            risk_score = min(risk_score, 0.18)
                    break
        except Exception:
            pass

    se_user = os.environ.get("SIGHTENGINE_API_USER", "").strip()
    se_secret = os.environ.get("SIGHTENGINE_API_SECRET", "").strip()
    if se_user and se_secret:
        try:
            import requests as _req
            _vis_img = image.convert('RGB')
            _vis_img.thumbnail((800, 800), Image.Resampling.BILINEAR)
            _sbuf = io.BytesIO()
            _vis_img.save(_sbuf, format='JPEG', quality=90)
            _sbuf.seek(0)
            _sr = _req.post(
                "https://api.sightengine.com/1.0/check.json",
                data={"models": "genai", "api_user": se_user, "api_secret": se_secret},
                files={"media": ("inspect.jpg", _sbuf.getvalue(), "image/jpeg")},
                timeout=12
            )
            if _sr.status_code == 200:
                _sdata = _sr.json()
                _ai_prob = float((_sdata.get("type") or {}).get("ai_generated", 0.0))
                if _ai_prob >= 0.70:
                    semantic_category = 'ai_generated'
                    risk_score = max(risk_score, min(0.96, 0.55 + 0.42 * _ai_prob))
                    indicators.insert(0, f"GenAI Pixel Classifier: {_ai_prob * 100:.0f}% synthetic AI generation probability.")
        except Exception:
            pass

    risk_score = float(np.clip(risk_score, 0.04, 0.96))
    is_tampered = risk_score >= 0.50

    is_ai_classified = is_tampered and (
        semantic_category == 'ai_generated'
        or bool(meta_hit)
        or (s_fft_peak >= 0.70 and s_ela < 0.55 and not composite_chroma_void and semantic_category != 'edited')
    )

    if is_tampered and is_ai_classified:
        verdict = "AI-GENERATED IMAGE"
        detection_type = "High-Confidence AI-Generated Media" if risk_score >= 0.75 else "Likely AI-Generated Image"
    elif is_tampered:
        verdict = "EDITED / MANIPULATED"
        if composite_chroma_void:
            detection_type = "Composite Collage / Graphic Edit"
        elif risk_score >= 0.75:
            detection_type = "High-Confidence Edited / Spliced Image"
        else:
            detection_type = "Likely Edited / Manipulated Real Image"
    elif risk_score >= 0.30:
        verdict = "AUTHENTIC IMAGE"
        detection_type = "Authentic Image (Mild Compression / Focus Variation)"
    else:
        verdict = "AUTHENTIC IMAGE"
        detection_type = "Authentic Camera Shot"

    if not is_tampered:
        clean_notes = []
        if meta_stats['has_camera_hardware']:
            clean_notes.append("Consistent compression history and authentic camera hardware EXIF verified.")
        else:
            clean_notes.append("Consistent compression profile and no corroborated tampering signatures found.")
        if s_noise >= 0.55 and s_ela < 0.45:
            clean_notes.append("Observed grain variation matches normal depth-of-field bokeh or web JPEG compression.")
        indicators = clean_notes
    elif not indicators:
        indicators.append("Multiple forensic compression and structural anomalies detected.")

    return {
        'filename': filename,
        'dimensions': f"{W_orig}x{H_orig}",
        'format': image.format or 'JPEG/PNG',
        'risk_score': round(risk_score, 3),
        'authenticity_score': round(1.0 - risk_score, 3),
        'is_tampered': is_tampered,
        'verdict': verdict,
        'detection_type': detection_type,
        'indicators': indicators,
        'ml_probability': None,
        'metrics': {
            'ela': ela_stats,
            'fft': fft_stats,
            'laplacian': lap_stats,
            'noise': noise_stats,
            'bag': bag_stats
        },
        'heatmap_b64': ela_heatmap_b64
    }
