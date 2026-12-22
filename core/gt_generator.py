import os
import time
import json
import numpy as np
import tifffile
from scipy.spatial import cKDTree

def compute_analytical_orientation_from_gad(
    gad_path='data/synthetic/raw/AJ_model_1.gad',
    tif_path='data/synthetic/raw/AJ_model_1.tif',
    out_vector_path='data/synthetic/precomputed/train/model_1_base_ori.npy',
    out_intensity_path='data/synthetic/precomputed/train/model_1_base_intensity.tif',
    sigma=1.0
):
    """
    Computes continuous 3D Gaussian distribution target I(x) = exp(-d(x, C)^2 / (2 * sigma^2)) with std = 1.0
    placed directly on the exact ground truth centerline C, along with 3D fiber unit orientation vectors.
    """
    alpha = 0.3  # TODO
    sigma_min = 0.7
    t0 = time.time()
    print(f"Loading GAD geometry file: {gad_path}...", flush=True)
    with open(gad_path, 'r', encoding='utf-8') as f:
        gad = json.load(f)

    print(f"Loading reference volume: {tif_path}...", flush=True)
    aj_vol = tifffile.imread(tif_path)
    D, H, W = aj_vol.shape

    voxel_length = gad['Domain']['VoxelLength'][0] # 1e-6 meters per voxel
    domain_length = np.array([
        gad['Domain']['LengthZ'][0] / voxel_length,
        gad['Domain']['LengthY'][0] / voxel_length,
        gad['Domain']['LengthX'][0] / voxel_length
    ], dtype=np.float32)

    num_objects = gad['NumberOfObjects']
    print(f"Parsing exact centerlines for {num_objects} fiber objects...", flush=True)

    all_spine_pts = []
    all_spine_tangs = []
    all_spine_objs = []
    all_spine_r = []
    spacings = []

    for obj_idx in range(1, num_objects + 1):
        obj_key = f'Object{obj_idx}'
        obj = gad[obj_key]
        p_keys = sorted([k for k in obj.keys() if k.startswith('Point')], key=lambda x: int(x[5:]))
        pts_list = []

        for pk in p_keys:
            p_val = obj[pk]
            if isinstance(p_val, dict) and 'Coord' in p_val:
                pts_list.append(p_val['Coord'][0])
            elif isinstance(p_val, (list, tuple)):
                pts_list.append(p_val[0])
        pts = np.array(pts_list, dtype=np.float32)
        pts_voxels = pts / voxel_length
        pts_zyx = pts_voxels[:, [2, 1, 0]]

        if len(pts_zyx) < 2:
            continue

        n_pts = len(pts_zyx)
        tangents = np.zeros_like(pts_zyx)
        tangents[0] = pts_zyx[1] - pts_zyx[0]
        tangents[-1] = pts_zyx[-1] - pts_zyx[-2]
        if n_pts > 2:
            tangents[1:-1] = (pts_zyx[2:] - pts_zyx[:-2]) / 2.0

        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        tangents = tangents / norms

        t_dense = np.linspace(0, 1, n_pts * 12)
        t_sparse = np.linspace(0, 1, n_pts)

        dense_z = np.interp(t_dense, t_sparse, pts_zyx[:, 0])
        dense_y = np.interp(t_dense, t_sparse, pts_zyx[:, 1])
        dense_x = np.interp(t_dense, t_sparse, pts_zyx[:, 2])
        dense_pts = np.column_stack([dense_z, dense_y, dense_x])

        dense_tz = np.interp(t_dense, t_sparse, tangents[:, 0])
        dense_ty = np.interp(t_dense, t_sparse, tangents[:, 1])
        dense_tx = np.interp(t_dense, t_sparse, tangents[:, 2])
        dense_tangs = np.column_stack([dense_tz, dense_ty, dense_tx])
        dense_t_norms = np.linalg.norm(dense_tangs, axis=1, keepdims=True)
        dense_t_norms[dense_t_norms == 0] = 1.0
        dense_tangs = dense_tangs / dense_t_norms

        all_spine_pts.append(dense_pts)
        all_spine_tangs.append(dense_tangs)
        all_spine_objs.append(np.full(len(dense_pts), obj_idx, dtype=np.int32))

        spacings.append(np.linalg.norm(np.diff(dense_pts, axis=0), axis=1).mean())
        r_vox = obj["Diameter"] / 2 / voxel_length
        all_spine_r.append(np.full(len(dense_pts), r_vox, np.float32))

    all_spine_pts = np.vstack(all_spine_pts) % domain_length
    all_spine_tangs = np.vstack(all_spine_tangs)
    all_spine_objs = np.concatenate(all_spine_objs)
    all_spine_r = np.concatenate(all_spine_r)
    print(f"Generated {len(all_spine_pts)} interpolated exact spine points across {num_objects} fibers.", flush=True)

    print("Building periodic 3D cKDTree for exact centerline Gaussian distribution & intersection subtraction...", flush=True)
    t_tree = time.time()
    kdtree = cKDTree(all_spine_pts, boxsize=domain_length)
    print(f"cKDTree built in {time.time() - t_tree:.2f}s", flush=True)

    # Query fiber volume voxels
    fiber_z, fiber_y, fiber_x = np.where(aj_vol > 0)
    fiber_coords = np.column_stack([fiber_z, fiber_y, fiber_x]).astype(np.float32)

    print(f"Querying exact centerline & intersection distances for {len(fiber_coords)} fiber voxels...", flush=True)
    t_query = time.time()
    max_radius = all_spine_r.max()
    k = min(len(all_spine_pts), int(np.ceil(2*(max_radius + 1)/np.min(spacings))) + 2)
    dists, indices = kdtree.query(fiber_coords, k=k, workers=-1)
    print(f"KDTree query complete in {time.time() - t_query:.2f}s!", flush=True)

    primary_indices = indices[:, 0]
    primary_dists = dists[:, 0]
    primary_objs = all_spine_objs[primary_indices]

    ori_vectors = np.zeros((D, H, W, 3), dtype=np.float32)
    matched_tangs = all_spine_tangs[primary_indices]
    ori_vectors[fiber_z, fiber_y, fiber_x] = matched_tangs

    # Identify 2nd nearest spine point belonging to a DIFFERENT fiber object ID
    matched_objs = all_spine_objs[indices] # (N, 8)
    diff_mask = matched_objs != primary_objs[:, None] # (N, 8) boolean mask

    has_diff = np.any(diff_mask, axis=1)
    diff_col_idx = np.argmax(diff_mask, axis=1) # index of first True column

    sec_dists = np.where(has_diff, dists[np.arange(len(dists)), diff_col_idx], 999.0)

    # 1. Single Fiber Centerline Gaussian Probability Field G1(x) in [0, 1]
    r1 = all_spine_r[primary_indices]
    sigma1 = np.maximum(sigma_min, alpha*r1)
    g1 = np.exp(- (primary_dists ** 2) / (2.0 * (sigma1 ** 2)))
    g1[g1 < 1e-4] = 0.0

    # 2. Intersection Gaussian Field G_cross(x) centered at crossing pixels (where two fibers intersect)
    r2 = all_spine_r[indices[np.arange(len(dists)), diff_col_idx]]
    delta = np.minimum(1.0, 0.5*np.minimum(r1, r2))
    s1, s2 = primary_dists - r1, sec_dists - r2
    cross_mask = has_diff & (s1 <= delta) & (s2 <= delta)
    g_cross = np.zeros_like(primary_dists)
    g_cross[cross_mask] = np.exp(- (np.maximum(s1,0)**2 + np.maximum(s2,0)**2) / (2.0 * (delta ** 2)))[cross_mask]

    # 3. Subtracted Probability Field I(x) = G1(x) - 1.5 * G_cross(x) in [-1, 1]
    # Single fiber centerlines -> +1.0
    # Background -> 0.0
    # Intersection pixels -> Negative probabilities dipping down to -1.0
    signed_intensity_values = np.clip(g1 - 1.5 * g_cross, -1.0, 1.0)

    intensity_field = np.zeros((D, H, W), dtype=np.float32)
    intensity_field[fiber_z, fiber_y, fiber_x] = signed_intensity_values

    os.makedirs(os.path.dirname(out_vector_path), exist_ok=True)
    os.makedirs(os.path.dirname(out_intensity_path), exist_ok=True)

    print(f"Saving orientation vector field to {out_vector_path}...", flush=True)
    np.save(out_vector_path, ori_vectors)

    print(f"Saving signed 3D probability target with subtracted intersection Gaussians to {out_intensity_path}...", flush=True)
    if out_intensity_path.endswith('.npy'):
        np.save(out_intensity_path, intensity_field)
    else:
        tifffile.imwrite(out_intensity_path, ((intensity_field + 1.0) * 0.5 * 65535.0).astype(np.uint16), compression='zlib')

    print(f"All precomputations done in {time.time() - t0:.2f}s!", flush=True)

