"""
run_inference.py
================
Runs GPU-accelerated 3D sliding-window inference:
  Intensity Specialist (IntensityUNet3D) -> continuous radial intensity potential field I(x) in [-1.0, 1.0]
"""

import os
import sys
import time
import argparse
import gc
import tempfile
import numpy as np
import torch
import tifffile
from tqdm import tqdm

# Ensure package root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.models import IntensityUNet3D, infer_base_channels_from_checkpoint


def get_default_input_volume(target_dir='data/fibers_to_segment'):
    """Finds and returns the first .tif, .tiff, or .npy file in the specified directory."""
    if os.path.isdir(target_dir):
        valid_exts = ('.tif', '.tiff', '.npy')
        files = [
            os.path.join(target_dir, f)
            for f in sorted(os.listdir(target_dir))
            if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(target_dir, f))
        ]
        if files:
            return files[0]
    return 'data/fibers_to_segment/COLLAGENCROP_003_0000.tif'


def predict_sliding_window(
    model,
    volume,
    out_npy_path,
    patch_size=64,
    stride=32,
    device='cuda',
    out_channels=1,
    batch_size=4,
    desc="Inference",
    temp_dir=None,
    chunk_size=32,
    show_pbar=True
):
    """3D sliding window inference with batched GPU acceleration, smooth Gaussian patch blending,
    and disk-backed memory-mapped accumulators with chunked normalization to eliminate RAM overflows.
    """
    D, H, W = volume.shape
    pad_d = (stride - (D - patch_size) % stride) % stride if D >= patch_size else patch_size - D
    pad_h = (stride - (H - patch_size) % stride) % stride if H >= patch_size else patch_size - H
    pad_w = (stride - (W - patch_size) % stride) % stride if W >= patch_size else patch_size - W

    Dp, Hp, Wp = D + pad_d, H + pad_h, W + pad_w

    temp_dir = temp_dir or os.path.dirname(os.path.abspath(out_npy_path)) or tempfile.gettempdir()
    os.makedirs(temp_dir, exist_ok=True)

    tag = desc.lower().replace(' ', '_')
    timestamp = int(time.time() * 1000)
    temp_accum_file = os.path.join(temp_dir, f"_temp_accum_{tag}_{timestamp}.dat")
    temp_count_file = os.path.join(temp_dir, f"_temp_count_{tag}_{timestamp}.dat")

    # Disk-backed accumulators to guarantee zero RAM overflow
    output_sum = np.lib.format.open_memmap(
        temp_accum_file,
        mode='w+',
        dtype=np.float32,
        shape=(out_channels, Dp, Hp, Wp)
    )
    count_map = np.lib.format.open_memmap(
        temp_count_file,
        mode='w+',
        dtype=np.float32,
        shape=(1, Dp, Hp, Wp)
    )
    output_sum[:] = 0.0
    count_map[:] = 0.0

    # 3D Gaussian window for smooth patch boundary blending
    sigma = patch_size / 4.0
    grid = np.linspace(-patch_size/2 + 0.5, patch_size/2 - 0.5, patch_size)
    gz, gy, gx = np.meshgrid(grid, grid, grid, indexing='ij')
    gaussian_weight = np.exp(-(gz**2 + gy**2 + gx**2) / (2 * sigma**2)).astype(np.float32)
    gaussian_weight /= gaussian_weight.max()

    vol_padded = np.pad(volume, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='reflect')

    z_steps = list(range(0, Dp - patch_size + 1, stride))
    y_steps = list(range(0, Hp - patch_size + 1, stride))
    x_steps = list(range(0, Wp - patch_size + 1, stride))

    coords = [(z, y, x) for z in z_steps for y in y_steps for x in x_steps]
    total_patches = len(coords)

    model.eval()
    if show_pbar:
        pbar = tqdm(
            range(0, total_patches, batch_size),
            desc=f"  {desc} ({total_patches} patches)",
            unit="batch",
            ncols=95,
            leave=False
        )
    else:
        pbar = range(0, total_patches, batch_size)

    with torch.no_grad():
        for b_idx in pbar:
            batch_coords = coords[b_idx:b_idx + batch_size]
            patches = [
                vol_padded[z:z+patch_size, y:y+patch_size, x:x+patch_size]
                for (z, y, x) in batch_coords
            ]
            batch_tensor = torch.from_numpy(np.stack(patches, axis=0)).unsqueeze(1).float().to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                preds = model(batch_tensor)  # (B, out_channels, D, H, W)

            preds_np = preds.float().cpu().numpy()

            for i, (z, y, x) in enumerate(batch_coords):
                output_sum[:, z:z+patch_size, y:y+patch_size, x:x+patch_size] += preds_np[i] * gaussian_weight
                count_map[:, z:z+patch_size, y:y+patch_size, x:x+patch_size] += gaussian_weight

            if show_pbar:
                pbar.set_postfix({'Done': f"{min(b_idx + batch_size, total_patches)}/{total_patches} ({min(100.0, (b_idx + batch_size)/total_patches*100):.1f}%)"})

    del vol_padded
    gc.collect()

    output_sum.flush()
    count_map.flush()

    # Normalize chunk-by-chunk directly into destination .npy file
    final_shape = (D, H, W) if out_channels == 1 else (out_channels, D, H, W)
    final_mmap = np.lib.format.open_memmap(out_npy_path, mode='w+', dtype=np.float32, shape=final_shape)

    for z_start in range(0, D, chunk_size):
        z_end = min(z_start + chunk_size, D)
        chunk_out = np.array(output_sum[:, z_start:z_end, :H, :W], copy=True)
        chunk_cnt = np.maximum(count_map[0, z_start:z_end, :H, :W], 1e-6)

        if out_channels == 1:
            final_mmap[z_start:z_end, :, :] = chunk_out[0] / chunk_cnt
        else:
            for c in range(out_channels):
                chunk_out[c] /= chunk_cnt
            final_mmap[:, z_start:z_end, :, :] = chunk_out

    final_mmap.flush()

    del output_sum, count_map
    gc.collect()

    if os.path.exists(temp_accum_file):
        try:
            os.remove(temp_accum_file)
        except Exception:
            pass

    if os.path.exists(temp_count_file):
        try:
            os.remove(temp_count_file)
        except Exception:
            pass

    return final_mmap


def run_inference(
    input_path=None,
    intensity_ckpt='checkpoints/best_intensity_unet.pth',
    patch_size=64,
    stride=32,
    batch_size=4,
    base_channels=32,
    output_prefix='outputs/fiber',
    chunk_size=32,
    export_npy=False
):
    if input_path is None:
        input_path = get_default_input_volume()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out_dir = os.path.dirname(output_prefix) if os.path.dirname(output_prefix) else '.'
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input volume not found: {input_path}")

    # 1. Load Raw Volume
    print(f"Loading input volume: {input_path}...", flush=True)
    raw_vol = np.asarray(np.load(input_path, mmap_mode='r')) if input_path.lower().endswith('.npy') else tifffile.imread(input_path)
    if raw_vol.dtype == bool:
        vol_float = raw_vol.astype(np.float32)
        raw_binary = raw_vol.astype(np.float32)
    elif raw_vol.max() > 1.0:
        vol_float = raw_vol.astype(np.float32) / 255.0
        raw_binary = (raw_vol > 127).astype(np.float32)
    else:
        vol_float = raw_vol.astype(np.float32)
        raw_binary = (raw_vol > 0.5).astype(np.float32)

    del raw_vol
    gc.collect()

    D, H, W = vol_float.shape
    fg_density = float(np.mean(vol_float > 0))
    print(f"Volume shape: {vol_float.shape} (Foreground density: {fg_density:.4f})", flush=True)

    # Save volume NPY only if requested (voluminous)
    if export_npy:
        out_npy_vol = f"{output_prefix}_volume.npy"
        np.save(out_npy_vol, raw_binary)
    else:
        out_npy_vol = input_path
    del raw_binary
    gc.collect()

    out_npy_int = f"{output_prefix}_intensity.npy"

    # 2. Predict Intensity Potential Field with Specialist 1
    print("\n--- Running Sliding Window Inference with IntensityUNet3D ---", flush=True)
    if os.path.exists(intensity_ckpt):
        ckpt_int = torch.load(intensity_ckpt, map_location=device)
        intensity_base_channels = infer_base_channels_from_checkpoint(ckpt_int, default=base_channels)
        intensity_model = IntensityUNet3D(in_channels=1, base_channels=intensity_base_channels).to(device)
        intensity_model.load_state_dict(ckpt_int['model_state_dict'])
        print(f"Loaded Intensity checkpoint: {intensity_ckpt}", flush=True)
    else:
        raise FileNotFoundError(f"Intensity checkpoint not found: {intensity_ckpt}")

    t_int = time.time()
    final_int_mmap = predict_sliding_window(
        intensity_model,
        vol_float,
        out_npy_path=out_npy_int,
        patch_size=patch_size,
        stride=stride,
        device=device,
        out_channels=1,
        batch_size=batch_size,
        desc="Intensity Specialist",
        temp_dir=out_dir,
        chunk_size=chunk_size
    )
    del intensity_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    int_min = float(final_int_mmap.min())
    int_max = float(final_int_mmap.max())
    print(f"Intensity prediction complete in {time.time()-t_int:.2f}s! Range: [{int_min:.3f}, {int_max:.3f}]", flush=True)

    # Streamed BigTIFF export in uint16
    tif_int_path = f"{output_prefix}_raw_probability.tif"
    temp_u16_path = f"{output_prefix}_u16.tmp"
    mmap_u16 = np.lib.format.open_memmap(temp_u16_path, mode='w+', dtype=np.uint16, shape=(D, H, W))
    for z_start in range(0, D, chunk_size):
        z_end = min(z_start + chunk_size, D)
        chunk = np.clip(final_int_mmap[z_start:z_end], 0.0, 1.0)
        mmap_u16[z_start:z_end] = (chunk * 65535.0).astype(np.uint16)
    mmap_u16.flush()
    del final_int_mmap
    gc.collect()

    tifffile.imwrite(tif_int_path, mmap_u16, compression='zlib', metadata={'axes': 'ZYX'}, bigtiff=True)
    del mmap_u16
    gc.collect()
    if os.path.exists(temp_u16_path):
        try:
            os.remove(temp_u16_path)
        except Exception:
            pass


    del vol_float
    gc.collect()

    print(f"\n================================================================================")
    if export_npy:
        print(f"  - Intensity Potential Field:   {out_npy_int}")
    print(f"  - Raw Probability TIFF:        {output_prefix}_raw_probability.tif")
    if export_npy and out_npy_vol and out_npy_vol.endswith('.npy'):
        print(f"  - Binary Volume:               {out_npy_vol}")
    print(f"================================================================================\n")

    return (
        out_npy_int if (os.path.exists(out_npy_int)) else None,
        out_npy_vol
    )


if __name__ == '__main__':
    _default_input = get_default_input_volume()
    parser = argparse.ArgumentParser(description="Sliding-Window Neural Field Inference")
    parser.add_argument('--input', type=str, default=_default_input, help=f"Path to input .tif volume (default: {_default_input})")
    parser.add_argument('--intensity-ckpt', type=str, default='checkpoints/best_intensity_unet.pth', help="Path to Intensity model checkpoint")
    parser.add_argument('--patch-size', type=int, default=64, help="3D sliding window patch cube size")
    parser.add_argument('--stride', type=int, default=32, help="Sliding window stride step")
    parser.add_argument('--batch-size', type=int, default=4, help="GPU batch size")
    parser.add_argument('--base-channels', type=int, default=32, help="U-Net base channel capacity")
    parser.add_argument('--chunk-size', type=int, default=32, help="Slice chunk size for memory-safe streaming")
    parser.add_argument('--output-prefix', type=str, default='outputs/fiber', help="Output path prefix (default: outputs/fiber)")
    parser.add_argument('--export-npy', action='store_true', default=False,
                        help="Export intermediate volumes as uncompressed .npy arrays (default: False)")
    args = parser.parse_args()

    run_inference(
        input_path=args.input,
        intensity_ckpt=args.intensity_ckpt,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        base_channels=args.base_channels,
        output_prefix=args.output_prefix,
        chunk_size=args.chunk_size,
        export_npy=args.export_npy
    )
