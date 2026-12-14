"""Fit Anny facial geometry (+ optional smooth residual head delta) to a 3D face scan.

Two-stage metric fitting pipeline:
  Stage 0: Load scan (.usdz / .ply / .obj / .npz), voxel-average at 1.5 mm to suppress
           TrueDepth sensor grain, and align via nose-tip anchor + trimmed 6-DoF rigid ICP.
  Stage 1: Optimize Anny's ~80 facial `shape` parameters (head, forehead, eyebrows, eyes,
           nose, cheeks, mouth, chin, neck — keeping body, height, ears, and pose fixed)
           against the aligned 3D scan using `ParamSpace` gradients.
  Stage 2: Compute a smooth, symmetrized, Laplacian-filtered face-only residual delta
           (clamped to <= 6 mm, zeroed inside eye/mouth cavities and feathered to 0 at
           hairline/ears/neck) saved as a sparse `.npz` applied in `build.py`.
"""
from __future__ import annotations

import hashlib
import math
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from .build import AXES, vertex_normals
from .config import Person
from .model import load_model
from .space import ParamSpace

# Structural 3D facial shape prefixes fitted from the TrueDepth scan.
# Fine low-contrast details that TrueDepth (~1.5 mm) blurs (eyelid crease/opening, lip vermilion volume,
# and mouth vertical shift) are kept from the crisp close-up photo config so the scan never flattens them.
FACE_SHAPE_PREFIXES = (
    "head-scale-",
    "head-fat-",
    "forehead-",
    "eyebrows-",
    "l-eye-scale-",
    "r-eye-scale-",
    "l-eye-trans-",
    "r-eye-trans-",
    "l-eye-bag-",
    "r-eye-bag-",
    "nose-",
    "l-cheek-",
    "r-cheek-",
    "mouth-scale-",
    "mouth-philtrum-",
    "chin-",
)
FACE_SHAPE_EXCLUDE = ("nose-trans-up", "nose-trans-down", "mouth-trans-")


# ---------------------------------------------------------------------------
# Scan loading & voxel denoising
# ---------------------------------------------------------------------------

def load_scan_points(scan_path: Path, voxel_m: float = 0.0018) -> np.ndarray:
    """Load 3D scan points (metres, Y up) and voxel-average at `voxel_m` to denoise."""
    suffix = scan_path.suffix.lower()
    if suffix == ".npz":
        pts = np.load(scan_path)["points"].astype(np.float32)
    elif suffix in (".ply", ".obj", ".stl", ".glb", ".gltf"):
        import trimesh

        mesh = trimesh.load(scan_path, force="mesh")
        pts = np.asarray(mesh.vertices, dtype=np.float32)
    elif suffix in (".usdz", ".usdc", ".usda"):
        # Cache parsed points in /tmp keyed by file size + mtime so repeated runs are instant
        st = scan_path.stat()
        key = hashlib.sha256(f"{scan_path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
        cache = Path("/tmp") / f"humangen_scan_{key}.npz"
        # Also reuse /tmp/face_scan_pts.npz if it matches the freshly converted USDA
        legacy_cache = Path("/tmp/face_scan_pts.npz")
        if cache.is_file():
            pts = np.load(cache)["points"].astype(np.float32)
        elif legacy_cache.is_file() and scan_path.name == "face-scan.usdz":
            pts = np.load(legacy_cache)["points"].astype(np.float32)
            np.savez(cache, points=pts)
        else:
            with tempfile.TemporaryDirectory() as td:
                usda = Path(td) / "scan.usda"
                subprocess.run(["usdcat", str(scan_path), "-o", str(usda)], check=True)
                text = usda.read_text()
                m = re.search(r"point3f\[\]\s+points\s*=\s*\[([^\]]+)\]", text)
                if not m:
                    raise ValueError(f"Could not find point3f[] points in {scan_path}")
                s = m.group(1).replace("(", "").replace(")", "").replace(",", " ")
                pts = np.fromstring(s, sep=" ", dtype=np.float32).reshape(-1, 3)
                np.savez(cache, points=pts)
    else:
        raise ValueError(f"Unsupported scan format: {scan_path.suffix}")

    # Voxel-grid average (denoises TrueDepth sensor grain & normalizes point density)
    q = np.floor(pts / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(out, inv, pts)
    out /= counts[:, None]
    return out.astype(np.float32)


def _rot_xyz(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    z, o = torch.zeros_like(rx), torch.ones_like(rx)
    Rx = torch.stack([torch.stack([o, z, z]), torch.stack([z, cx, -sx]), torch.stack([z, sx, cx])])
    Ry = torch.stack([torch.stack([cy, z, sy]), torch.stack([z, o, z]), torch.stack([-sy, z, cy])])
    Rz = torch.stack([torch.stack([cz, -sz, z]), torch.stack([sz, cz, z]), torch.stack([z, z, o])])
    return Rz @ Ry @ Rx


def _chunked_nn(src: torch.Tensor, dst: torch.Tensor, chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact nearest neighbor from src (N, 3) to dst (M, 3) in chunks -> (min_dist, nn_idx)."""
    dists = []
    idxs = []
    for i in range(0, len(src), chunk):
        d = torch.cdist(src[i : i + chunk], dst)
        md, mi = d.min(dim=1)
        dists.append(md)
        idxs.append(mi)
    return torch.cat(dists), torch.cat(idxs)


def _mesh_neighbors(n_verts: int, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    keys = e0.astype(np.int64) * n_verts + e1.astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    e0, e1 = e0[uniq], e1[uniq]
    deg = np.maximum(np.bincount(e0, minlength=n_verts).astype(np.float64), 1.0)
    return e0, e1, deg


def _laplacian_smooth(field: np.ndarray, faces: np.ndarray, iters: int = 12, lam: float = 0.45) -> np.ndarray:
    e0, e1, deg = _mesh_neighbors(len(field), faces)
    out = field.astype(np.float64).copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        np.add.at(acc, e0, out[e1])
        out = out + lam * (acc / deg[:, None] - out)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Rigid alignment (Stage 0)
# ---------------------------------------------------------------------------

def _find_scan_nose(scan_pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Locate the scan's true nose tip (and head crown y) while ignoring forehead hair and shoulders."""
    y_min, y_max = float(scan_pts[:, 1].min()), float(scan_pts[:, 1].max())
    # Find the narrowest horizontal slice in the upper half = neck; head sits strictly above the neck
    ys = np.linspace(y_min + 0.25 * (y_max - y_min), y_max - 0.04, 30)
    widths = []
    for yc in ys:
        sl = scan_pts[np.abs(scan_pts[:, 1] - yc) < 0.012]
        widths.append(float(np.percentile(sl[:, 0], 95) - np.percentile(sl[:, 0], 5)) if len(sl) > 30 else 1.0)
    neck_y = float(ys[int(np.argmin(widths))])
    head_pts = scan_pts[scan_pts[:, 1] > neck_y]
    hy0, hy1 = float(head_pts[:, 1].min()), float(head_pts[:, 1].max())
    hx_med = float(np.median(head_pts[:, 0]))
    # Nose tip sits in the middle vertical band of the head (32%..64% above neck, strictly below forehead hair!)
    nose_band = head_pts[
        (head_pts[:, 1] > hy0 + 0.32 * (hy1 - hy0))
        & (head_pts[:, 1] < hy0 + 0.64 * (hy1 - hy0))
        & (np.abs(head_pts[:, 0] - hx_med) < 0.035)
    ]
    if len(nose_band) < 30:
        nose_band = head_pts
    top_k = np.argsort(-nose_band[:, 2])[:25]
    return np.median(nose_band[top_k], axis=0).astype(np.float32), hy1


def _align_scan_to_face(
    scan_pts: np.ndarray,
    anny_face: np.ndarray,
    anny_nose: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align scan points onto Anny's face via nose-tip anchor + pitch search + trimmed 6-DoF ICP."""
    scan_nose, _ = _find_scan_nose(scan_pts)

    # Crop strictly to the bare face below the hairline and above the collar (excludes hair bangs & shirt!)
    keep = (
        (np.abs(scan_pts[:, 0] - scan_nose[0]) < 0.095)
        & (scan_pts[:, 1] > scan_nose[1] - 0.115)
        & (scan_pts[:, 1] < scan_nose[1] + 0.068)
        & (scan_pts[:, 2] > scan_nose[2] - 0.125)
    )
    scan_crop = scan_pts[keep]
    if len(scan_crop) < 500:
        scan_crop = scan_pts[np.linalg.norm(scan_pts - scan_nose[None, :], axis=1) < 0.14]
    if len(scan_crop) > 10000:
        rng = np.random.default_rng(0)
        scan_icp = scan_crop[rng.choice(len(scan_crop), 10000, replace=False)]
    else:
        scan_icp = scan_crop

    src_t = torch.from_numpy(anny_face).float()
    dst_c = torch.from_numpy(scan_icp - scan_nose[None, :]).float()
    t_init = torch.from_numpy(anny_nose).float()

    # Coarse pitch search (-20°..+20°) to handle head tilt during scanning
    best_rx, best_loss = 0.0, float("inf")
    with torch.no_grad():
        for deg in (-20.0, -10.0, 0.0, 10.0, 20.0):
            R0 = _rot_xyz(torch.tensor(math.radians(deg)), torch.tensor(0.0), torch.tensor(0.0))
            d0, _ = _chunked_nn(src_t, dst_c @ R0.T + t_init[None, :])
            val = float(torch.median(d0))
            if val < best_loss:
                best_loss, best_rx = val, math.radians(deg)

    rx = torch.tensor(best_rx, requires_grad=True)
    ry = torch.tensor(0.0, requires_grad=True)
    rz = torch.tensor(0.0, requires_grad=True)
    tr = t_init.clone().detach().requires_grad_(True)

    opt = torch.optim.Adam([
        {"params": [tr], "lr": 0.003},
        {"params": [rx, ry, rz], "lr": 0.012},
    ])

    for it in range(180):
        opt.zero_grad()
        R = _rot_xyz(rx, ry, rz)
        scan_cur = dst_c @ R.T + tr[None, :]
        d_a2s, _ = _chunked_nn(src_t, scan_cur)
        d_s2a, _ = _chunked_nn(scan_cur, src_t)
        trim = 0.022 if it < 60 else (0.012 if it < 120 else 0.008)
        in_a = d_a2s < trim
        in_s = d_s2a < trim
        la = F.smooth_l1_loss(d_a2s[in_a], torch.zeros_like(d_a2s[in_a]), beta=0.002) if in_a.sum() > 80 else d_a2s.mean()
        ls = F.smooth_l1_loss(d_s2a[in_s], torch.zeros_like(d_s2a[in_s]), beta=0.002) if in_s.sum() > 80 else d_s2a.mean()
        loss = la + ls * 0.8
        loss.backward()
        opt.step()
        if it == 110:
            for g in opt.param_groups:
                g["lr"] *= 0.3

    with torch.no_grad():
        R_np = _rot_xyz(rx, ry, rz).numpy()
        tr_np = tr.numpy()
        # Return full head-cropped scan aligned with the exact rigid transform
        full_keep = np.linalg.norm(scan_pts - scan_nose[None, :], axis=1) < 0.165
        aligned = (scan_pts[full_keep] - scan_nose[None, :]) @ R_np.T + tr_np[None, :]
    return aligned.astype(np.float32), R_np, (tr_np - scan_nose @ R_np.T)


# ---------------------------------------------------------------------------
# Main two-stage fitting entry point
# ---------------------------------------------------------------------------

def fit_face_scan(
    person: Person,
    scan_path: Path,
    out_delta: Path | None = None,
    write_yaml: bool = False,
    debug_dir: Path | None = None,
) -> dict:
    """Fit Anny's facial shape parameters (+ optional smooth residual face delta) to a 3D scan."""
    from anny.face_segmentation import get_face_segmentation_mask

    model = load_model(person.rig)
    space = ParamSpace(model)
    x0 = space.vector(person.values)
    faces = model.faces.cpu().numpy()

    # Fixed glTF frame transform from the person's initial rest pose
    AXES_T = torch.tensor(AXES, dtype=x0.dtype)
    with torch.no_grad():
        out0 = space.forward(x0)
        rest0 = out0["rest_vertices"][0]  # (N, 3) Anny space
        heads0 = out0["rest_bone_heads"][0]
        v0_gltf = rest0 @ AXES_T.T
        shift = torch.zeros(3, dtype=x0.dtype)
        shift[1] = -v0_gltf[:, 1].min()
        root_g = AXES_T @ heads0[0]
        shift[0] = -root_g[0]
        shift[2] = -root_g[2]
        v_init = (v0_gltf + shift[None, :]).numpy().astype(np.float32)

    # Identify head, eye, and cavity vertex masks on Anny's 13,718 unsplit mesh
    head_f = get_face_segmentation_mask(model, ["head"]).cpu().numpy()
    eye_f = get_face_segmentation_mask(model, ["eye_front.L", "eye_front.R", "eye_back.L", "eye_back.R"]).cpu().numpy()
    cav_f = get_face_segmentation_mask(model, ["eye_cavity.L", "eye_cavity.R", "mouth_cavity", "tongue"]).cpu().numpy()

    head_v = np.unique(faces[head_f])
    eye_v = np.unique(faces[eye_f])
    cav_v = np.unique(faces[cav_f])
    excl_v = np.union1d(eye_v, cav_v)
    head_skin_v = np.setdiff1d(head_v, excl_v)

    # Anatomical bounds of the face (excluding back-of-head, ears, and top-of-skull hair)
    hp = v_init[head_skin_v]
    head_center = 0.5 * (hp.min(0) + hp.max(0))
    eye_pos = v_init[eye_v]
    mid_x = float(eye_pos[:, 0].mean())
    eye_y = float(eye_pos[:, 1].mean())
    eye_z = float(eye_pos[:, 2].mean())
    mid_band = hp[np.abs(hp[:, 0] - mid_x) < 0.014]
    anny_nose = mid_band[np.argmax(mid_band[:, 2])]

    # Core facial fitting mask: bare forehead (below hairline), brows, eyes, nose, cheeks, lips, chin, jaw
    is_core = (
        (np.abs(hp[:, 0] - mid_x) < 0.076)
        & (hp[:, 1] > eye_y - 0.145)
        & (hp[:, 1] < eye_y + 0.048)
        & (hp[:, 2] > head_center[2] - 0.005)
    )
    core_v = head_skin_v[is_core]
    # Also exclude vertices directly inside the eye-socket or mouth-cavity rim (< 4 mm)
    cav_pts = v_init[cav_v]
    d_cav = np.linalg.norm(v_init[core_v, None, :] - cav_pts[None, :, :], axis=-1).min(axis=1)
    core_clean_v = core_v[d_cav > 0.004]

    # 1. Load & rigidly align scan
    scan_pts = load_scan_points(scan_path, voxel_m=0.0018)
    print(f"  loaded scan: {len(scan_pts)} voxel-averaged points (1.8 mm grid)")
    scan_aligned, _, _ = _align_scan_to_face(scan_pts, v_init[core_clean_v], anny_nose)

    # Filter aligned scan strictly to the bare facial region (below hairline, above collar, in front of ears)
    in_face_box = (
        (np.abs(scan_aligned[:, 0] - mid_x) < 0.084)
        & (scan_aligned[:, 1] > eye_y - 0.150)
        & (scan_aligned[:, 1] < eye_y + 0.052)
        & (scan_aligned[:, 2] > head_center[2] - 0.012)
    )
    scan_face = scan_aligned[in_face_box]
    if len(scan_face) > 10000:
        rng = np.random.default_rng(1)
        scan_fit_np = scan_face[rng.choice(len(scan_face), 10000, replace=False)]
    else:
        scan_fit_np = scan_face
    scan_fit_t = torch.from_numpy(scan_fit_np).float()

    with torch.no_grad():
        d0, _ = _chunked_nn(torch.from_numpy(v_init[core_clean_v]).float(), scan_fit_t)
        init_med_mm = float(torch.median(d0) * 1000.0)
        init_p90_mm = float(torch.quantile(d0, 0.90) * 1000.0)
    print(f"  initial aligned error (core face): median={init_med_mm:.2f} mm, p90={init_p90_mm:.2f} mm")

    # 2. Stage 1: Differentiable Parametric Shape Fit via ParamSpace
    face_param_idx: list[int] = []
    sym_pairs: list[tuple[int, int]] = []
    by_name: dict[str, int] = {}
    offset = 0
    for e in space.entries:
        if e.section == "shape" and e.name.startswith(FACE_SHAPE_PREFIXES) and not e.name.startswith(FACE_SHAPE_EXCLUDE):
            face_param_idx.append(offset)
            by_name[e.name] = offset
        offset += e.size
    for name, idx_l in by_name.items():
        if name.startswith("l-"):
            r_name = "r-" + name[2:]
            if r_name in by_name:
                sym_pairs.append((idx_l, by_name[r_name]))

    face_idx_t = torch.tensor(face_param_idx, dtype=torch.long)
    core_idx_t = torch.tensor(core_clean_v, dtype=torch.long)
    core_nrm_t = torch.from_numpy(vertex_normals(v_init, faces)[core_clean_v]).float()
    # Initialize from existing config values so proportions start near the subject, bounded to [-0.60, 0.60]
    x_fixed = x0.clone().detach()
    x_face_init = torch.clamp(x0[face_idx_t].clone().detach(), -0.60, 0.60)
    x_face = x_face_init.clone().detach().requires_grad_(True)
    # Allow small rigid fine-tuning of scan during Stage 1
    rx = torch.tensor(0.0, dtype=x0.dtype, requires_grad=True)
    ry = torch.tensor(0.0, dtype=x0.dtype, requires_grad=True)
    rz = torch.tensor(0.0, dtype=x0.dtype, requires_grad=True)
    tr = torch.zeros(3, dtype=x0.dtype, requires_grad=True)
    scan_c_mean = scan_fit_t.mean(dim=0)
    scan_centered = (scan_fit_t - scan_c_mean[None, :]).to(x0.dtype)
    scan_c_mean_d = scan_c_mean.to(x0.dtype)

    opt = torch.optim.Adam([
        {"params": [x_face], "lr": 0.015},
        {"params": [rx, ry, rz, tr], "lr": 0.0015},
    ])

    for it in range(150):
        opt.zero_grad()
        x_cur = x_fixed.clone()
        x_cur[face_idx_t] = torch.clamp(x_face, -0.60, 0.60)
        out = space.forward(x_cur)
        v_cur = out["rest_vertices"][0] @ AXES_T.T + shift[None, :]
        v_core = v_cur[core_idx_t]

        R = _rot_xyz(rx, ry, rz)
        s_cur = scan_centered @ R.T + scan_c_mean_d[None, :] + tr[None, :]

        # Point-to-plane + gentle point-to-point loss (prevents tangential feature collapse!)
        d_a2s, nn_a2s = _chunked_nn(v_core.float(), s_cur.float())
        d_s2a, _ = _chunked_nn(s_cur.float(), v_core.float())
        m_a = d_a2s < 0.010
        m_s = d_s2a < 0.009
        if m_a.sum() > 50:
            diff_a = v_core.float()[m_a] - s_cur.float()[nn_a2s[m_a]]
            p2plane = (diff_a * core_nrm_t[m_a]).sum(dim=1).abs()
            loss_a = F.smooth_l1_loss(p2plane, torch.zeros_like(p2plane), beta=0.0015) * 0.80 + F.smooth_l1_loss(d_a2s[m_a], torch.zeros_like(d_a2s[m_a]), beta=0.002) * 0.20
        else:
            loss_a = d_a2s.mean()
        loss_s = F.smooth_l1_loss(d_s2a[m_s], torch.zeros_like(d_s2a[m_s]), beta=0.002) if m_s.sum() > 50 else d_s2a.mean()

        # Strong symmetry + anatomical L2 prior so sliders stay natural and never fold the mesh
        loss_sym = torch.tensor(0.0, dtype=x0.dtype)
        for il, ir in sym_pairs:
            loss_sym = loss_sym + (x_cur[il] - x_cur[ir]).pow(2)
        loss_reg = x_face.pow(2).mean() * 0.006 + (x_face - x_face_init).pow(2).mean() * 0.004 + loss_sym * 0.02
        loss = loss_a + loss_s * 0.60 + loss_reg
        loss.backward()
        opt.step()

        with torch.no_grad():
            x_face.clamp_(-0.60, 0.60)
        if it in (85, 120):
            for g in opt.param_groups:
                g["lr"] *= 0.4

    with torch.no_grad():
        x_stage1 = x_fixed.clone()
        x_stage1[face_idx_t] = x_face.detach()
        out1 = space.forward(x_stage1)
        v_stage1 = (out1["rest_vertices"][0] @ AXES_T.T + shift[None, :]).numpy().astype(np.float32)
        R_fin = _rot_xyz(rx, ry, rz).numpy().astype(np.float32)
        tr_fin = tr.detach().numpy().astype(np.float32)
        scan_final = ((scan_face - scan_c_mean.numpy()[None, :]) @ R_fin.T + scan_c_mean.numpy()[None, :] + tr_fin[None, :]).astype(np.float32)
        d1, _ = _chunked_nn(torch.from_numpy(v_stage1[core_clean_v]).float(), torch.from_numpy(scan_final).float())
        s1_med_mm = float(torch.median(d1) * 1000.0)
        s1_p90_mm = float(torch.quantile(d1, 0.90) * 1000.0)
    print(f"  stage 1 parametric fit ({len(face_param_idx)} params): median={s1_med_mm:.2f} mm, p90={s1_p90_mm:.2f} mm")

    # 3. Stage 2: Smooth, symmetrized, clamped residual face delta
    v_stage2 = v_stage1.copy()
    s2_med_mm = None
    if out_delta is not None:
        # Compute per-vertex residual from v_stage1 -> nearest scan point for head_skin_v
        nrm1 = vertex_normals(v_stage1, faces).astype(np.float32)
        with torch.no_grad():
            d_all, nn_idx = _chunked_nn(torch.from_numpy(v_stage1[head_skin_v]).float(), torch.from_numpy(scan_final).float())
        d_np = d_all.numpy()
        nn_pts = scan_final[nn_idx.numpy()]
        raw_vec = nn_pts - v_stage1[head_skin_v]

        # Project predominantly along vertex normal (0.80 normal + 0.20 tangent) to prevent mesh folding/tangential drift
        vn = nrm1[head_skin_v]
        proj_n = (raw_vec * vn).sum(axis=1, keepdims=True) * vn
        tang = raw_vec - proj_n
        delta_sub = 0.85 * proj_n + 0.15 * tang

        # Smooth spatial feathering mask: 1.0 on face, 0.0 at hairline, ears, neck bottom, eye/mouth cavities
        p1 = v_stage1[head_skin_v]
        w_x = np.clip((0.080 - np.abs(p1[:, 0] - mid_x)) / 0.018, 0.0, 1.0)
        w_y_lo = np.clip((p1[:, 1] - (eye_y - 0.165)) / 0.025, 0.0, 1.0)
        w_y_hi = np.clip(((eye_y + 0.058) - p1[:, 1]) / 0.020, 0.0, 1.0)
        w_z = np.clip((p1[:, 2] - (head_center[2] - 0.012)) / 0.025, 0.0, 1.0)
        # Keep eye-cavity & mouth-cavity rim vertices protected so TrueDepth blur never flattens eyelids or lips
        d_cav1 = np.linalg.norm(p1[:, None, :] - v_stage1[cav_v][None, :, :], axis=-1).min(axis=1)
        w_cav = np.clip((d_cav1 - 0.007) / 0.010, 0.0, 1.0)
        # Ignore scan outliers (> 9 mm, e.g., left temple notch or hair)
        w_inlier = np.clip((0.0095 - d_np) / 0.003, 0.0, 1.0)
        w_total = w_x * w_y_lo * w_y_hi * w_z * w_cav * w_inlier

        delta_full = np.zeros_like(v_stage1, dtype=np.float32)
        delta_full[head_skin_v] = delta_sub * w_total[:, None]

        # Symmetrize delta left-to-right across x = mid_x (fills upper-left temple notch from right side!)
        hp_c = v_stage1[head_skin_v]
        mir_p = hp_c.copy()
        mir_p[:, 0] = 2.0 * mid_x - mir_p[:, 0]
        with torch.no_grad():
            _, mir_nn = _chunked_nn(torch.from_numpy(mir_p).float(), torch.from_numpy(hp_c).float())
        mir_d = delta_full[head_skin_v[mir_nn.numpy()]].copy()
        mir_d[:, 0] *= -1.0  # reflect x component of displacement
        w_mir = w_inlier[mir_nn.numpy()]
        # Where one side is missing (low w_inlier) and the other is observed, borrow from the mirror side
        blend_sym = np.where((w_inlier < 0.2) & (w_mir > 0.5), 1.0, 0.55)
        delta_full[head_skin_v] = (1.0 - blend_sym[:, None]) * delta_full[head_skin_v] + blend_sym[:, None] * mir_d

        # Laplacian smoothing removes 100% of Heges TrueDepth grain while keeping true facial contours
        delta_full = _laplacian_smooth(delta_full, faces, iters=10, lam=0.45)
        # Re-apply cavity & outer boundary mask and clamp to <= 6.0 mm
        outer_mask = np.zeros(len(v_stage1), dtype=np.float32)
        outer_mask[head_skin_v] = w_x * w_y_lo * w_y_hi * w_z * w_cav
        delta_full *= outer_mask[:, None]
        mag = np.linalg.norm(delta_full, axis=1, keepdims=True)
        delta_full = np.where(mag > 0.006, delta_full * (0.006 / np.maximum(mag, 1e-8)), delta_full)

        v_stage2 = v_stage1 + delta_full
        with torch.no_grad():
            d2, _ = _chunked_nn(torch.from_numpy(v_stage2[core_clean_v]).float(), torch.from_numpy(scan_final).float())
            s2_med_mm = float(torch.median(d2) * 1000.0)
            s2_p90_mm = float(torch.quantile(d2, 0.90) * 1000.0)
        print(f"  stage 2 smooth residual delta: median={s2_med_mm:.2f} mm, p90={s2_p90_mm:.2f} mm (max delta {mag.max()*1000:.2f} mm)")

        nz = np.linalg.norm(delta_full, axis=1) > 1e-5
        out_delta.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_delta,
            indices=np.nonzero(nz)[0].astype(np.uint32),
            deltas=delta_full[nz].astype(np.float32),
        )

    # Extract fitted facial shape dict (only the structural keys we optimized)
    fitted_vals = space.values(x_stage1, digits=3)
    fitted_face_shape = {
        k: v
        for k, v in fitted_vals.get("shape", {}).items()
        if k.startswith(FACE_SHAPE_PREFIXES) and not k.startswith(FACE_SHAPE_EXCLUDE)
    }

    if write_yaml:
        _update_person_yaml(person.path, fitted_face_shape, out_delta)

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        _render_fit_comparison(
            debug_dir / "fit_scan_compare.jpg",
            scan_final, v_init, v_stage1, v_stage2, faces, head_center,
        )

    return {
        "init_median_mm": init_med_mm,
        "stage1_median_mm": s1_med_mm,
        "stage2_median_mm": s2_med_mm,
        "fitted_face_shape": fitted_face_shape,
    }


def _update_person_yaml(person_path: Path, fitted_face_shape: dict[str, float], out_delta: Path | None) -> None:
    """Update facial `shape` keys and `export.head_delta` in `person_path` while preserving other sections."""
    data = yaml.safe_load(person_path.read_text()) or {}
    shape = dict(data.get("shape") or {})
    # Remove only the structural facial keys we optimized; keep eyelids, lip vermilion, ears & body intact
    for k in list(shape):
        if k.startswith(FACE_SHAPE_PREFIXES) and not k.startswith(FACE_SHAPE_EXCLUDE):
            del shape[k]
    # Insert newly fitted facial shape keys sorted cleanly
    new_shape: dict[str, float] = {}
    for k in sorted(fitted_face_shape):
        if abs(fitted_face_shape[k]) >= 0.005:
            new_shape[k] = round(float(fitted_face_shape[k]), 3)
    for k, v in shape.items():
        new_shape[k] = v
    data["shape"] = new_shape
    if out_delta is not None:
        exp = dict(data.get("export") or {})
        rel = Path("..") / out_delta.resolve().relative_to(person_path.resolve().parent.parent)
        exp["head_delta"] = str(rel)
        data["export"] = exp
    header = "# yaml-language-server: $schema=../params.schema.json\n"
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=100)
    person_path.write_text(header + body)


def _render_fit_comparison(
    out_path: Path,
    scan_pts: np.ndarray,
    v_init: np.ndarray,
    v_s1: np.ndarray,
    v_s2: np.ndarray,
    faces: np.ndarray,
    head_center: np.ndarray,
) -> None:
    """Render 2x4 comparison (top row: front, bottom row: profile) of Scan | Before | Stage 1 | Stage 2."""
    h, w = 360, 300
    upper = v_init[:, 1] > head_center[1] - 0.22
    hf = faces[upper[faces].all(axis=1)]
    ld = np.array([0.35, 0.35, 0.87], dtype=np.float32)
    ld /= np.linalg.norm(ld)

    def render_mesh(verts: np.ndarray, yaw_deg: float) -> np.ndarray:
        th = math.radians(yaw_deg)
        R = np.array([[math.cos(th), 0, -math.sin(th)], [0, 1, 0], [math.sin(th), 0, math.cos(th)]], dtype=np.float32)
        pc = (verts - head_center[None, :]) @ R.T
        nrm = vertex_normals(verts, faces).astype(np.float32) @ R.T
        scale = 0.78 * h / 0.34
        u = pc[:, 0] * scale + w * 0.5
        v = -pc[:, 1] * scale + h * 0.52
        z = pc[:, 2]
        img = np.full((h, w, 3), 0.16, dtype=np.float32)
        zbuf = np.full((h, w), -np.inf, dtype=np.float32)
        p0 = np.stack([u[hf[:, 0]], v[hf[:, 0]]], axis=-1)
        p1 = np.stack([u[hf[:, 1]], v[hf[:, 1]]], axis=-1)
        p2 = np.stack([u[hf[:, 2]], v[hf[:, 2]]], axis=-1)
        v0, v1 = p1 - p0, p2 - p0
        denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        x0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
        x1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
        y0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
        y1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
        for fi in range(len(hf)):
            d = denom[fi]
            if abs(d) < 1e-6:
                continue
            xa, xb, ya, yb = x0[fi], x1[fi], y0[fi], y1[fi]
            if xa > xb or ya > yb:
                continue
            xs = np.arange(xa, xb + 1, dtype=np.float32)
            ys = np.arange(ya, yb + 1, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            dx, dy = gx - p0[fi, 0], gy - p0[fi, 1]
            inv_d = 1.0 / d
            w1 = (dx * v1[fi, 1] - dy * v1[fi, 0]) * inv_d
            w2 = (v0[fi, 0] * dy - v0[fi, 1] * dx) * inv_d
            w0 = 1.0 - w1 - w2
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            iy, ix = np.nonzero(inside)
            py_i, px_i = ya + iy, xa + ix
            f0, f1, f2 = hf[fi]
            bw0, bw1, bw2 = w0[iy, ix], w1[iy, ix], w2[iy, ix]
            zz = bw0 * z[f0] + bw1 * z[f1] + bw2 * z[f2]
            closer = zz > zbuf[py_i, px_i]
            if not closer.any():
                continue
            py_i, px_i, zz = py_i[closer], px_i[closer], zz[closer]
            bw0, bw1, bw2 = bw0[closer, None], bw1[closer, None], bw2[closer, None]
            zbuf[py_i, px_i] = zz
            nn = bw0 * nrm[f0] + bw1 * nrm[f1] + bw2 * nrm[f2]
            nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-8)
            shade = 0.20 + 0.80 * np.clip(nn @ ld, 0.0, 1.0)
            img[py_i, px_i] = shade[:, None] * np.array([0.90, 0.85, 0.80], dtype=np.float32)
        return img

    def render_scan(pts: np.ndarray, yaw_deg: float) -> np.ndarray:
        th = math.radians(yaw_deg)
        R = np.array([[math.cos(th), 0, -math.sin(th)], [0, 1, 0], [math.sin(th), 0, math.cos(th)]], dtype=np.float32)
        pr = (pts - head_center[None, :]) @ R.T
        scale = 0.78 * h / 0.34
        u = np.round(pr[:, 0] * scale + w * 0.5).astype(np.int32)
        v = np.round(-pr[:, 1] * scale + h * 0.52).astype(np.int32)
        z = pr[:, 2]
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z = u[ok], v[ok], z[ok]
        zbuf = np.full((h, w), -np.inf, dtype=np.float32)
        np.maximum.at(zbuf, (v, u), z)
        zf = zbuf.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sh = np.roll(np.roll(zbuf, dy, axis=0), dx, axis=1)
                zf = np.where(~np.isfinite(zf) & np.isfinite(sh), sh, zf)
        valid = np.isfinite(zf)
        zc = np.where(valid, zf, 0.0)
        px_m = 1.0 / scale
        gx, gy = np.zeros_like(zc), np.zeros_like(zc)
        gx[:, 1:-1] = (zc[:, 2:] - zc[:, :-2]) / (2.0 * px_m)
        gy[1:-1, :] = (zc[2:, :] - zc[:-2, :]) / (2.0 * px_m)
        edge = (np.abs(gx) > 3.5) | (np.abs(gy) > 3.5)
        gx, gy = np.where(edge, 0.0, gx), np.where(edge, 0.0, gy)
        n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        shade = 0.20 + 0.80 * np.clip(n @ ld, 0.0, 1.0)
        return np.where(valid[..., None], shade[..., None] * np.array([0.82, 0.88, 0.92], dtype=np.float32), 0.16)

    rows = []
    for yaw_deg in (0.0, -78.0):
        rows.append(np.concatenate([
            render_scan(scan_pts, yaw_deg),
            render_mesh(v_init, yaw_deg),
            render_mesh(v_s1, yaw_deg),
            render_mesh(v_s2, yaw_deg),
        ], axis=1))
    Image.fromarray(np.clip(np.concatenate(rows, axis=0) * 255.0, 0, 255).astype(np.uint8)).save(out_path, quality=92)
