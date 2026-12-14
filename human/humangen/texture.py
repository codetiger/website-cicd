"""Layered, lighting-free skin & facial-feature texture synthesis from reference photos.

Instead of projecting raw photo pixels (which bakes in directional lighting, shadows,
and painted-on scalp hair), this pipeline extracts lighting-invariant chromatic and
structural traits from the aligned reference photos and composites Anny's UV atlas
layer by layer on a clean, uniform, bald base skin canvas:

  Layer 0 — Clean Base Skin & Organic Micro-Pattern:
            Measured white-balanced mid-cheek/forehead skin albedo across the entire
            body & bald scalp (zero directional lighting, zero scalp hair) + subtle
            anatomical hemoglobin/melanin undertones + multi-scale pore grain.
  Layer 1 — Lips:
            Topology-aligned vermilion border (from 3D mouth-cavity boundary), tinted
            with the subject's lighting-cancelled lip-to-skin pigment ratio + subtle
            lip-crease normal & glossier roughness.
  Layer 2 — Eyebrows:
            Lighting-cancelled brow hair density extracted from the aligned photos
            (pixel luminance normalized by local surrounding forehead skin), symmetrized
            and composited with natural hair pigment + directional brow-hair strokes.
  Layer 3 — Facial Hair / Beard Stubble & Mustache:
            Lighting-cancelled stubble coverage envelope extracted from the lower face
            across the 5 aligned views (high-pass follicle contrast + local-skin
            normalization, zero chin/jaw shadow bake), synthesized as crisp fine
            follicles with optional subtle salt-and-pepper flecks.
  Layer 4 — Subtle Lash Line & Eye Rim:
            Fine dark lash line along the 3D eyelid margin (from eye-cavity boundary)
            while keeping eyelids clean skin for blink morphs.
  PBR Maps — Zone-aware `skin_roughness.png` (glossier lips/T-zone, matte brows/stubble)
            and lighting-free `skin_normal.jpg` (skin pores, brow/stubble micro-relief,
            subtle lip creases).
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from .build import build
from .config import Person

VIEW_PRIORS: list[tuple[str, float, float]] = [
    ("halfright", -45.0, 1.0),
    ("halfleft", 45.0, 1.0),
    ("front", 0.0, 1.25),
    ("right", -90.0, 0.85),
    ("left", 90.0, 0.85),
]


@dataclass
class ViewData:
    name: str
    path: Path
    yaw_init_deg: float
    priority: float
    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1], white-balanced
    fg_mask: np.ndarray  # (H, W) bool
    head_mask: np.ndarray  # (H, W) bool
    skin_mask: np.ndarray  # (H, W) bool
    hair_mask: np.ndarray  # (H, W) bool


@dataclass
class CameraParams:
    yaw: float
    pitch: float
    roll: float
    focal: float
    tx: float
    ty: float
    tz: float


# ---------------------------------------------------------------------------
# Image discovery, white balance, and segmentation
# ---------------------------------------------------------------------------

def discover_close_views(photos_dir: Path) -> list[tuple[Path, float, float]]:
    """Find close-up head/neck photos and infer initial yaw priors from filenames."""
    exts = {".jpg", ".jpeg", ".png"}
    files = sorted(p for p in photos_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    found: list[tuple[Path, float, float]] = []
    for p in files:
        stem = p.stem.lower()
        if "close" not in stem:
            continue
        for token, yaw, prio in VIEW_PRIORS:
            if token in stem:
                found.append((p, yaw, prio))
                break
    if not found:
        raise FileNotFoundError(
            f"No close-up reference photos (*close*front/left/right/halfleft/halfright*) found in {photos_dir}"
        )
    return found


def _morph_close(mask: torch.Tensor, k: int) -> torch.Tensor:
    pad = k // 2
    x = mask[None, None].float()
    x = F.max_pool2d(x, k, stride=1, padding=pad)
    x = -F.max_pool2d(-x, k, stride=1, padding=pad)
    return x[0, 0] > 0.5


def _morph_open(mask: torch.Tensor, k: int) -> torch.Tensor:
    pad = k // 2
    x = mask[None, None].float()
    x = -F.max_pool2d(-x, k, stride=1, padding=pad)
    x = F.max_pool2d(x, k, stride=1, padding=pad)
    return x[0, 0] > 0.5


def _erode(mask: torch.Tensor, k: int) -> torch.Tensor:
    pad = k // 2
    x = mask[None, None].float()
    x = -F.max_pool2d(-x, k, stride=1, padding=pad)
    return x[0, 0] > 0.5


def _largest_top_component(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    h, w = mask.shape
    y0 = int(ys.min())
    top_xs = xs[ys <= y0 + 10]
    seed_x = int(np.median(top_xs))
    sy = min(h - 1, y0 + 4)
    if not mask[sy, seed_x]:
        sy, seed_x = int(ys[0]), int(xs[0])
    vis = np.zeros((h, w), dtype=bool)
    vis[sy, seed_x] = True
    stack = [(sy, seed_x)]
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and mask[ny, nx]:
                vis[ny, nx] = True
                stack.append((ny, nx))
    return vis


def _flood_background(is_bg_cand: np.ndarray) -> np.ndarray:
    h, w = is_bg_cand.shape
    visited = np.zeros((h, w), dtype=bool)
    stack: list[tuple[int, int]] = []
    for x in range(w):
        if is_bg_cand[0, x]:
            visited[0, x] = True
            stack.append((0, x))
    for y in range(h):
        if is_bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            stack.append((y, 0))
        if is_bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            stack.append((y, w - 1))
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                stack.append((ny, nx))
    return visited


def load_and_segment_view(path: Path, yaw_deg: float, priority: float, work_max_dim: int = 1024) -> ViewData:
    im = Image.open(path).convert("RGB")
    w0, h0 = im.size
    scale = min(1.0, work_max_dim / max(w0, h0))
    if scale < 1.0:
        im = im.resize((int(round(w0 * scale)), int(round(h0 * scale))), Image.Resampling.LANCZOS)
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    h, w, _ = rgb.shape

    bw, bh = max(8, w // 12), max(8, h // 12)
    corners = np.concatenate([
        rgb[:bh, :bw].reshape(-1, 3),
        rgb[:bh, w - bw :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(corners, axis=0)

    if float(bg_med.mean()) > 0.45:
        gain = np.clip(0.86 / np.maximum(bg_med, 0.05), 0.75, 1.35).astype(np.float32)
        rgb = np.clip(rgb * gain[None, None, :], 0.0, 1.0)
        bg_med = np.clip(bg_med * gain, 0.0, 1.0)

    sh, sw = h // 2, w // 2
    rgb_s = np.asarray(
        Image.fromarray((rgb * 255).astype(np.uint8)).resize((sw, sh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    lum_s = 0.299 * rgb_s[..., 0] + 0.587 * rgb_s[..., 1] + 0.114 * rgb_s[..., 2]
    chroma_s = rgb_s.max(-1) - rgb_s.min(-1)
    dist_bg = np.linalg.norm(rgb_s - bg_med[None, None, :], axis=-1)
    bg_cand = (dist_bg < 0.30) & (lum_s > 0.40) & (chroma_s < 0.11)
    fg_s = ~_flood_background(bg_cand)
    fg_t = _morph_close(_morph_open(torch.from_numpy(fg_s), 5), 7)
    fg_mask = F.interpolate(fg_t[None, None].float(), size=(h, w), mode="nearest")[0, 0].numpy() > 0.5

    ys_fg, xs_fg = np.nonzero(fg_mask)
    y_top = int(ys_fg.min()) if len(ys_fg) else 0
    x_mid = int(np.median(xs_fg)) if len(xs_fg) else w // 2
    x_span = max(20, int(xs_fg.max() - xs_fg.min())) if len(xs_fg) else w

    lum_full = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    face_box = np.zeros((h, w), dtype=bool)
    face_box[
        y_top + int(0.22 * (h - y_top)) : y_top + int(0.52 * (h - y_top)),
        max(0, x_mid - x_span // 5) : min(w, x_mid + x_span // 5),
    ] = True
    skin_ref_px = rgb[fg_mask & face_box & (lum_full > 0.24)]
    skin_med = np.median(skin_ref_px, axis=0) if len(skin_ref_px) > 50 else np.array([0.45, 0.34, 0.29], dtype=np.float32)

    bot_slice = np.zeros((h, w), dtype=bool)
    bot_slice[int(h * 0.86) :, :] = True
    shirt_samples = rgb[fg_mask & bot_slice]
    if len(shirt_samples) > 100:
        shirt_med = np.median(shirt_samples, axis=0)
        d_shirt = np.linalg.norm(rgb - shirt_med[None, None, :], axis=-1)
        d_skin = np.linalg.norm(rgb - skin_med[None, None, :], axis=-1)
        rgb_norm = rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1e-4)
        sh_norm = shirt_med / max(float(shirt_med.sum()), 1e-4)
        sk_norm = skin_med / max(float(skin_med.sum()), 1e-4)
        dc_shirt = np.linalg.norm(rgb_norm - sh_norm[None, None, :], axis=-1)
        dc_skin = np.linalg.norm(rgb_norm - sk_norm[None, None, :], axis=-1)
        shirt_cand = fg_mask & (
            ((d_shirt < 0.28) & (d_shirt < d_skin * 0.85))
            | ((dc_shirt < 0.08) & (dc_shirt < dc_skin * 0.75))
        )
        shirt_cand[: y_top + int(0.58 * (h - y_top)), :] = False
        sc_s = shirt_cand[::2, ::2]
        sh_h, sh_w = sc_s.shape
        vis_sh = np.zeros((sh_h, sh_w), dtype=bool)
        st: list[tuple[int, int]] = []
        for x in range(sh_w):
            if sc_s[sh_h - 1, x]:
                vis_sh[sh_h - 1, x] = True
                st.append((sh_h - 1, x))
        while st:
            cy, cx = st.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh_h and 0 <= nx < sh_w and not vis_sh[ny, nx] and sc_s[ny, nx]:
                    vis_sh[ny, nx] = True
                    st.append((ny, nx))
        shirt_t = _morph_close(_morph_open(torch.from_numpy(vis_sh), 3), 11)
        shirt_mask = F.interpolate(shirt_t[None, None].float(), size=(h, w), mode="nearest")[0, 0].numpy() > 0.5
    else:
        shirt_mask = np.zeros((h, w), dtype=bool)

    head_s = _largest_top_component((fg_mask & ~shirt_mask)[::2, ::2])
    head_t = _morph_open(_morph_close(torch.from_numpy(head_s), 5), 5)
    head_mask = F.interpolate(head_t[None, None].float(), size=(h, w), mode="nearest")[0, 0].numpy() > 0.5

    ys_h = np.nonzero(head_mask)[0]
    y_h0, y_h1 = (int(ys_h.min()), int(ys_h.max())) if len(ys_h) else (0, h - 1)
    hair_cand = head_mask & (lum_full < 0.20)
    hair_cand[y_h0 + int(0.68 * (y_h1 - y_h0)) :, :] = False
    hair_mask = _morph_close(_morph_open(torch.from_numpy(hair_cand), 5), 7).numpy()
    skin_mask = head_mask & ~hair_mask

    return ViewData(
        name=path.stem,
        path=path,
        yaw_init_deg=yaw_deg,
        priority=priority,
        rgb=rgb,
        fg_mask=fg_mask,
        head_mask=head_mask,
        skin_mask=skin_mask,
        hair_mask=hair_mask,
    )


# ---------------------------------------------------------------------------
# Fast 2D distance transform, SDF, and camera alignment
# ---------------------------------------------------------------------------

def _distance_transform_2d(binary_mask: np.ndarray, max_steps: int = 64) -> np.ndarray:
    m = torch.from_numpy(binary_mask.astype(np.float32))[None, None]
    INF = float(max_steps + 10)
    dist = torch.where(m > 0.5, torch.full_like(m, INF), torch.zeros_like(m))
    offsets = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
    ]
    for _ in range(max_steps):
        padded = F.pad(dist, (1, 1, 1, 1), mode="replicate")
        nxt = dist
        h, wd = dist.shape[2], dist.shape[3]
        for dy, dx, w in offsets:
            cand = padded[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + wd] + w
            nxt = torch.minimum(nxt, cand)
        if torch.equal(nxt, dist):
            break
        dist = nxt
    return dist[0, 0].numpy()


def _signed_distance_field(mask: np.ndarray, max_steps: int = 64) -> np.ndarray:
    return _distance_transform_2d(~mask, max_steps=max_steps) - _distance_transform_2d(mask, max_steps=max_steps)


def _rotation_matrix_t(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cr, sr = torch.cos(roll), torch.sin(roll)
    z, o = torch.zeros_like(yaw), torch.ones_like(yaw)
    Ry = torch.stack([torch.stack([cy, z, -sy]), torch.stack([z, o, z]), torch.stack([sy, z, cy])])
    Rx = torch.stack([torch.stack([o, z, z]), torch.stack([z, cp, -sp]), torch.stack([z, sp, cp])])
    Rz = torch.stack([torch.stack([cr, -sr, z]), torch.stack([sr, cr, z]), torch.stack([z, z, o])])
    return Rz @ Rx @ Ry


def _project_points_t(
    pts_c: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
    roll: torch.Tensor,
    focal: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
    tz: torch.Tensor,
    h: int,
    w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    R = _rotation_matrix_t(yaw, pitch, roll)
    p_cam = pts_c @ R.T
    depth = torch.clamp(tz - p_cam[:, 2], min=0.05)
    f_px = focal * float(h)
    u = (p_cam[:, 0] + tx) / depth * f_px + 0.5 * w
    v = -(p_cam[:, 1] + ty) / depth * f_px + 0.5 * h
    return u, v, depth


def _detect_eyes_front(view: ViewData) -> tuple[np.ndarray, np.ndarray] | None:
    ys, xs = np.nonzero(view.skin_mask)
    if len(xs) < 200:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    sh, sw = y1 - y0, x1 - x0
    ry0, ry1 = y0 + int(0.24 * sh), y0 + int(0.42 * sh)
    xm = (x0 + x1) // 2
    lum = 0.299 * view.rgb[..., 0] + 0.587 * view.rgb[..., 1] + 0.114 * view.rgb[..., 2]
    chroma = view.rgb.max(-1) - view.rgb.min(-1)

    def find_eye(xa: int, xb: int) -> np.ndarray | None:
        patch = lum[ry0:ry1, xa:xb]
        ch = chroma[ry0:ry1, xa:xb]
        mask = view.head_mask[ry0:ry1, xa:xb]
        if patch.size == 0 or mask.sum() < 50:
            return None
        ph, pw = patch.shape
        sclera = np.clip((patch - 0.36) * 3.0, 0.0, 1.0) * np.clip((0.14 - ch) * 8.0, 0.0, 1.0)
        s_t = torch.from_numpy(sclera)[None, None].float()
        near_sclera = F.max_pool2d(F.pad(s_t, (8, 8, 4, 4), mode="replicate"), (9, 17), stride=1)[0, 0].numpy()
        dark_pupil = np.clip(0.18 - patch, 0.0, 0.18)
        score = dark_pupil * (0.05 + near_sclera * 10.0) * mask
        if score.max() < 1e-4:
            return None
        thr = np.percentile(score[score > 0], 92) if (score > 0).sum() > 20 else score.max() * 0.6
        w_m = np.where(score >= thr, score, 0.0)
        s = w_m.sum()
        if s <= 1e-8:
            return None
        ey = float((w_m * np.arange(ph)[:, None]).sum() / s) + ry0
        ex = float((w_m * np.arange(pw)[None, :]).sum() / s) + xa
        return np.array([ex, ey], dtype=np.float32)

    right_eye = find_eye(x0 + int(0.16 * sw), xm - int(0.06 * sw))
    left_eye = find_eye(xm + int(0.06 * sw), x1 - int(0.16 * sw))
    if left_eye is None or right_eye is None:
        return None
    dx = left_eye[0] - right_eye[0]
    dy = abs(left_eye[1] - right_eye[1])
    if dx < 0.15 * sw or dx > 0.65 * sw or dy > 0.06 * sh:
        return None
    return left_eye, right_eye


def align_camera_to_view(
    view: ViewData,
    head_verts_c: np.ndarray,
    head_normals: np.ndarray,
    crown_mask: np.ndarray,
    eye_L_c: np.ndarray,
    eye_R_c: np.ndarray,
) -> CameraParams:
    h, _ = view.head_mask.shape
    ds = max(1, h // 256)
    hm_s = view.head_mask[::ds, ::ds]
    sm_s = view.skin_mask[::ds, ::ds]
    hs, ws = hm_s.shape

    sdf_head = torch.from_numpy(_signed_distance_field(hm_s, max_steps=64)).float()
    sdf_skin = torch.from_numpy(_signed_distance_field(sm_s, max_steps=64)).float()

    sm_t = torch.from_numpy(sm_s)
    hm_t = torch.from_numpy(hm_s)
    outer_skin_contour = (hm_t & ~_erode(hm_t, 3)) & sm_t
    cy, cx = np.nonzero(outer_skin_contour.numpy())
    if len(cx) < 30:
        cy, cx = np.nonzero((hm_t & ~_erode(hm_t, 3)).numpy())
    if len(cx) > 400:
        idx = np.linspace(0, len(cx) - 1, 400, dtype=int)
        cy, cx = cy[idx], cx[idx]
    contour_xy = torch.tensor(np.stack([cx, cy], axis=1), dtype=torch.float32)

    ys_s, xs_s = np.nonzero(sm_s)
    if len(xs_s) < 50:
        ys_s, xs_s = np.nonzero(hm_s)
    box_h_px = max(20.0, float(ys_s.max() - ys_s.min()))
    box_cx, box_cy = float(xs_s.mean()), float(ys_s.mean())
    mesh_h = float(head_verts_c[:, 1].max() - head_verts_c[:, 1].min())

    focal_val = 1.65
    tz_init = float(np.clip((focal_val * hs * (mesh_h * 0.90)) / box_h_px, 0.45, 2.5))
    tx_init = (box_cx - 0.5 * ws) * tz_init / (focal_val * hs)
    ty_init = -(box_cy - 0.5 * hs) * tz_init / (focal_val * hs)

    step = max(1, len(head_verts_c) // 1600)
    pts_t = torch.tensor(head_verts_c[::step], dtype=torch.float32)
    nrm_t = torch.tensor(head_normals[::step], dtype=torch.float32)
    non_crown = torch.tensor(~crown_mask[::step], dtype=torch.bool)
    eye_L_t = torch.tensor(eye_L_c[None, :], dtype=torch.float32)
    eye_R_t = torch.tensor(eye_R_c[None, :], dtype=torch.float32)

    eyes_det = _detect_eyes_front(view) if abs(view.yaw_init_deg) < 20.0 else None
    eye_L_obs = torch.tensor(eyes_det[0] / ds, dtype=torch.float32) if eyes_det is not None else None
    eye_R_obs = torch.tensor(eyes_det[1] / ds, dtype=torch.float32) if eyes_det is not None else None

    yaw_init = math.radians(view.yaw_init_deg)
    yaw = torch.tensor(yaw_init, dtype=torch.float32, requires_grad=True)
    pitch = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    roll = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    tx = torch.tensor(tx_init, dtype=torch.float32, requires_grad=True)
    ty = torch.tensor(ty_init, dtype=torch.float32, requires_grad=True)
    tz = torch.tensor(tz_init, dtype=torch.float32, requires_grad=True)
    focal = torch.tensor(focal_val, dtype=torch.float32)

    opt = torch.optim.Adam([
        {"params": [tx, ty, tz], "lr": 0.015},
        {"params": [yaw, pitch, roll], "lr": 0.02},
    ])
    sdf_h_grid, sdf_s_grid = sdf_head[None, None], sdf_skin[None, None]

    for it in range(220):
        opt.zero_grad()
        u, v, _ = _project_points_t(pts_t, yaw, pitch, roll, focal, tx, ty, tz, hs, ws)
        gx = (u / (ws - 1.0)) * 2.0 - 1.0
        gy = (v / (hs - 1.0)) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)[None, None]

        sd_h = F.grid_sample(sdf_h_grid, grid, align_corners=True, padding_mode="border")[0, 0, 0]
        sd_s = F.grid_sample(sdf_s_grid, grid, align_corners=True, padding_mode="border")[0, 0, 0]
        loss_inside = F.relu(sd_h).pow(2).mean()
        loss_skin_in = F.relu(sd_s[non_crown] - 1.5).pow(2).mean()

        proj_xy = torch.stack([u, v], dim=-1)
        min_d = torch.cdist(contour_xy, proj_xy).min(dim=1).values
        loss_contour = F.smooth_l1_loss(min_d, torch.zeros_like(min_d), beta=4.0)

        R = _rotation_matrix_t(yaw, pitch, roll)
        nz = (nrm_t @ R.T)[:, 2]
        sil_w = torch.exp(-(nz / 0.22).pow(2)) * non_crown.float()
        loss_sil = (sd_h.abs() * sil_w).sum() / (sil_w.sum() + 1e-6)

        loss_eyes = torch.tensor(0.0)
        if eye_L_obs is not None and eye_R_obs is not None:
            uL, vL, _ = _project_points_t(eye_L_t, yaw, pitch, roll, focal, tx, ty, tz, hs, ws)
            uR, vR, _ = _project_points_t(eye_R_t, yaw, pitch, roll, focal, tx, ty, tz, hs, ws)
            loss_eyes = (
                (uL[0] - eye_L_obs[0]).pow(2) + (vL[0] - eye_L_obs[1]).pow(2)
                + (uR[0] - eye_R_obs[0]).pow(2) + (vR[0] - eye_R_obs[1]).pow(2)
            ) * 0.08

        loss_reg = (yaw - yaw_init).pow(2) * 14.0 + pitch.pow(2) * 40.0 + roll.pow(2) * 60.0
        loss = loss_inside * 1.6 + loss_skin_in * 0.5 + loss_contour * 1.4 + loss_sil * 0.6 + loss_eyes + loss_reg
        loss.backward()
        opt.step()

        with torch.no_grad():
            tz.clamp_(0.35, 3.0)
            pitch.clamp_(-0.22, 0.22)
            roll.clamp_(-0.12, 0.12)
            yaw.clamp_(yaw_init - 0.30, yaw_init + 0.30)
        if it == 140:
            for g in opt.param_groups:
                g["lr"] *= 0.3

    return CameraParams(
        yaw=float(yaw.detach()), pitch=float(pitch.detach()), roll=float(roll.detach()),
        focal=float(focal.detach()), tx=float(tx.detach()), ty=float(ty.detach()), tz=float(tz.detach()),
    )


# ---------------------------------------------------------------------------
# UV rasterizer, Z-buffer, and lighting-free feature extraction
# ---------------------------------------------------------------------------

def rasterize_uv_atlas(
    uvs: np.ndarray,
    faces: np.ndarray,
    positions: np.ndarray,
    normals: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    nrm_map = np.zeros((size, size, 3), dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    uv_px = uvs * (size - 1)
    p0, p1, p2 = uv_px[faces[:, 0]], uv_px[faces[:, 1]], uv_px[faces[:, 2]]
    x0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, size - 1)
    x1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, size - 1)
    y0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, size - 1)
    y1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, size - 1)
    v0, v1 = p1 - p0, p2 - p0
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]

    for fi in range(len(faces)):
        d = denom[fi]
        if abs(d) < 1e-8:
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
        py, px = ya + iy, xa + ix
        bw0, bw1, bw2 = w0[iy, ix, None], w1[iy, ix, None], w2[iy, ix, None]
        f0, f1, f2 = faces[fi]
        pos_map[py, px] = bw0 * positions[f0] + bw1 * positions[f1] + bw2 * positions[f2]
        n = bw0 * normals[f0] + bw1 * normals[f1] + bw2 * normals[f2]
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        nrm_map[py, px] = n
        valid[py, px] = True

    return pos_map, nrm_map, valid


def rasterize_zbuffer(pts_c: np.ndarray, faces: np.ndarray, cam: CameraParams, h: int, w: int) -> np.ndarray:
    with torch.no_grad():
        u_t, v_t, z_t = _project_points_t(
            torch.from_numpy(pts_c).float(),
            torch.tensor(cam.yaw), torch.tensor(cam.pitch), torch.tensor(cam.roll),
            torch.tensor(cam.focal), torch.tensor(cam.tx), torch.tensor(cam.ty), torch.tensor(cam.tz),
            h, w,
        )
    u, v, z = u_t.numpy(), v_t.numpy(), z_t.numpy()
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    p0 = np.stack([u[faces[:, 0]], v[faces[:, 0]]], axis=-1)
    p1 = np.stack([u[faces[:, 1]], v[faces[:, 1]]], axis=-1)
    p2 = np.stack([u[faces[:, 2]], v[faces[:, 2]]], axis=-1)
    v0, v1 = p1 - p0, p2 - p0
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    x0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
    x1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
    y1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
    z0, z1, z2 = z[faces[:, 0]], z[faces[:, 1]], z[faces[:, 2]]
    for fi in range(len(faces)):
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
        py, px = ya + iy, xa + ix
        zz = w0[iy, ix] * z0[fi] + w1[iy, ix] * z1[fi] + w2[iy, ix] * z2[fi]
        zbuf[py, px] = np.minimum(zbuf[py, px], zz)
    return zbuf


def _box_blur(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Fast separable-like multi-pass box blur (approximates Gaussian) on (H, W) or (H, W, C)."""
    is_2d = img.ndim == 2
    x = torch.from_numpy(img[None, None] if is_2d else img.transpose(2, 0, 1)[None]).float()
    k = 2 * radius + 1
    for _ in range(passes):
        x = F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="replicate"), k, stride=1)
    out = x[0, 0].numpy() if is_2d else x[0].numpy().transpose(1, 2, 0)
    return out


def _fbm_noise(h: int, w: int, seed: int, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Zero-mean multi-scale value noise in [-1, 1] via bilinear upsampling."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    w_sum = 0.0
    for grid_sz, amp in octaves:
        raw = rng.normal(0.0, 1.0, (1, 1, grid_sz, grid_sz)).astype(np.float32)
        up = F.interpolate(torch.from_numpy(raw), size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
        acc += up * amp
        w_sum += amp
    return acc / max(w_sum, 1e-6)


def _dilate_uv_gutters(img: np.ndarray, valid: np.ndarray, radius: int = 12) -> np.ndarray:
    x = torch.from_numpy(img.transpose(2, 0, 1))[None].float()
    m = torch.from_numpy(valid.astype(np.float32))[None, None]
    for _ in range(radius):
        xm = F.avg_pool2d(F.pad(x * m, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        mm = F.avg_pool2d(F.pad(m, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        fill = xm / torch.clamp(mm, min=1e-6)
        grow = (m < 0.5) & (mm > 1e-5)
        x = torch.where(grow, fill, x)
        m = torch.where(grow, torch.ones_like(m), m)
    return np.clip(x[0].numpy().transpose(1, 2, 0), 0.0, 1.0)


def _sample_views_to_uv(
    views: list[ViewData],
    cams: list[CameraParams],
    all_verts_c: np.ndarray,
    zbuf_faces: np.ndarray,
    uv_pos: np.ndarray,
    uv_nrm: np.ndarray,
    head_center: np.ndarray,
    project_uv: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample lighting-normalized relative features (darkness & high-pass follicle energy) from aligned views.

    Returns:
      rel_dark (H, W) float32: local darkness ratio `1 - lum / local_skin_lum` (0 = clean skin, >0 = darker feature)
      stubble_hp (H, W) float32: high-frequency follicle/stubble texture energy (lighting-invariant!)
      ref_rgb (H, W, 3) float32: fused reference RGB (used ONLY for measuring clean skin/lip/hair color statistics)
    """
    py_idx, px_idx = np.nonzero(project_uv)
    pts_uv_c = torch.from_numpy(uv_pos[py_idx, px_idx] - head_center[None, :]).float()
    nrm_uv = torch.from_numpy(uv_nrm[py_idx, px_idx]).float()

    acc_dark = np.zeros((size, size), dtype=np.float32)
    acc_hp = np.zeros((size, size), dtype=np.float32)
    acc_rgb = np.zeros((size, size, 3), dtype=np.float32)
    acc_w = np.zeros((size, size), dtype=np.float32)

    for v, cam in zip(views, cams):
        vh, vw, _ = v.rgb.shape
        zh, zw = vh // 2, vw // 2
        zbuf = rasterize_zbuffer(all_verts_c, zbuf_faces, cam, zh, zw)
        feather_s = np.clip((_distance_transform_2d(v.head_mask[::2, ::2], max_steps=16) - 4.0) / 10.0, 0.0, 1.0)

        # Compute lighting-invariant local feature channels in image space BEFORE projecting:
        lum = 0.299 * v.rgb[..., 0] + 0.587 * v.rgb[..., 1] + 0.114 * v.rgb[..., 2]
        # Wide local envelope (~38 px radius) approximates local skin illumination; dividing by it cancels shadows!
        lum_env = np.maximum(_box_blur(lum, radius=24, passes=2), 0.08)
        # Local darkness ratio (highlights eyebrows, stubble, lip border without macro shading)
        img_dark = np.clip(1.0 - lum / lum_env, 0.0, 1.0)
        # High-frequency follicle energy (stubble hairs are 1..4 px wide dark speckles)
        lum_med = _box_blur(lum, radius=4, passes=2)
        img_hp = np.clip((lum_med - lum) / np.maximum(lum_med, 0.10), 0.0, 1.0)
        img_hp = _box_blur(img_hp, radius=7, passes=2) * 4.5  # smooth follicle density envelope

        with torch.no_grad():
            u_t, v_t, z_t = _project_points_t(
                pts_uv_c,
                torch.tensor(cam.yaw), torch.tensor(cam.pitch), torch.tensor(cam.roll),
                torch.tensor(cam.focal), torch.tensor(cam.tx), torch.tensor(cam.ty), torch.tensor(cam.tz),
                vh, vw,
            )
            R = _rotation_matrix_t(torch.tensor(cam.yaw), torch.tensor(cam.pitch), torch.tensor(cam.roll))
            cos_theta = (nrm_uv @ R.T)[:, 2].numpy()

        u_np, v_np, z_np = u_t.numpy(), v_t.numpy(), z_t.numpy()
        in_bounds = (u_np >= 1) & (u_np < vw - 2) & (v_np >= 1) & (v_np < vh - 2) & (cos_theta > 0.22)
        zu = np.clip(np.round(u_np * 0.5).astype(np.int32), 0, zw - 1)
        zv = np.clip(np.round(v_np * 0.5).astype(np.int32), 0, zh - 1)
        f_val = feather_s[zv, zu]
        visible = in_bounds & (z_np <= zbuf[zv, zu] + 0.009) & (f_val > 0.05)

        feat_img = np.concatenate([v.rgb, img_dark[..., None], img_hp[..., None]], axis=-1)  # (H, W, 5)
        img_t = torch.from_numpy(feat_img.transpose(2, 0, 1))[None].float()
        gx = torch.from_numpy((u_np / (vw - 1.0)) * 2.0 - 1.0).float()
        gy = torch.from_numpy((v_np / (vh - 1.0)) * 2.0 - 1.0).float()
        grid = torch.stack([gx, gy], dim=-1)[None, None]
        samp = F.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0, :].T.numpy()

        w_tex = np.where(visible, (np.maximum(cos_theta, 0.0) ** 2.5) * f_val * v.priority, 0.0).astype(np.float32)
        acc_rgb[py_idx, px_idx] += samp[:, :3] * w_tex[:, None]
        acc_dark[py_idx, px_idx] += samp[:, 3] * w_tex
        acc_hp[py_idx, px_idx] += samp[:, 4] * w_tex
        acc_w[py_idx, px_idx] += w_tex

    obs = acc_w > 0.05
    ref_rgb = np.zeros((size, size, 3), dtype=np.float32)
    rel_dark = np.zeros((size, size), dtype=np.float32)
    stubble_hp = np.zeros((size, size), dtype=np.float32)
    ref_rgb[obs] = acc_rgb[obs] / acc_w[obs, None]
    rel_dark[obs] = acc_dark[obs] / acc_w[obs]
    stubble_hp[obs] = acc_hp[obs] / acc_w[obs]
    return rel_dark, stubble_hp, ref_rgb


def _symmetrize_3d_map(
    field: np.ndarray,
    uv_pos: np.ndarray,
    mask: np.ndarray,
    mid_x: float,
    blend: float = 0.75,
) -> np.ndarray:
    """Symmetrize a scalar UV map across x = mid_x (runs on a 512..1024 grid for speed on 2048 atlases)."""
    h, w = field.shape
    ds = max(1, h // 1024)
    f_s = field[::ds, ::ds]
    p_s = uv_pos[::ds, ::ds]
    m_s = mask[::ds, ::ds]
    ys, xs = np.nonzero(m_s)
    if len(xs) < 100:
        return field
    pts = p_s[ys, xs]
    q = np.round((pts - np.array([mid_x, 0.0, 0.0], dtype=np.float32)) * 400.0).astype(np.int32)
    lut: dict[tuple[int, int, int], float] = {}
    vals = f_s[ys, xs]
    for i in range(len(xs)):
        lut[(int(q[i, 0]), int(q[i, 1]), int(q[i, 2]))] = float(vals[i])

    out_s = f_s.copy()
    for i in range(len(xs)):
        mx, my, mz = -int(q[i, 0]), int(q[i, 1]), int(q[i, 2])
        mv = lut.get((mx, my, mz))
        if mv is None:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    mv = lut.get((mx + dx, my + dy, mz))
                    if mv is not None:
                        break
                if mv is not None:
                    break
        if mv is not None:
            out_s[ys[i], xs[i]] = (1.0 - blend) * vals[i] + blend * 0.5 * (vals[i] + mv)
    if ds == 1:
        return out_s
    return F.interpolate(torch.from_numpy(out_s)[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()


# ---------------------------------------------------------------------------
# Main layered texture synthesis
# ---------------------------------------------------------------------------

def bake_textures(
    person: Person,
    photos_dir: Path,
    out_dir: Path,
    size: int = 2048,
    debug_dir: Path | None = None,
) -> dict[str, Path]:
    """Synthesize lighting-free layered skin_albedo.jpg, skin_roughness.png, and skin_normal.jpg."""
    from anny.face_segmentation import get_anny_root_dir

    bare_person = Person(
        path=person.path,
        rig=person.rig,
        values=person.values,
        export=person.export,
        seed_text=person.seed_text,
    )
    rigged = build(bare_person)
    skin_faces = rigged.primitives["skin"].astype(np.int64)
    eye_faces = rigged.primitives["eye"].astype(np.int64)
    pos = rigged.positions.astype(np.float32)
    nrm = rigged.normals.astype(np.float32)
    uvs = rigged.uvs.astype(np.float32)

    anny_root = get_anny_root_dir()
    seg_meta = yaml.safe_load((anny_root / "data/segmentation/body_parts_segmentation.yaml").read_text())
    seg_img = Image.open(anny_root / "data/segmentation/body_parts_segmentation.png").convert("RGB")
    seg_arr = np.asarray(seg_img.resize((size, size), Image.Resampling.NEAREST))
    head_uv_seg = np.all(seg_arr == np.asarray(seg_meta["colors"]["head"]), axis=-1)
    hand_uv_seg = (
        np.all(seg_arr == np.asarray(seg_meta["colors"]["hand.L"]), axis=-1)
        | np.all(seg_arr == np.asarray(seg_meta["colors"]["hand.R"]), axis=-1)
    )
    foot_uv_seg = (
        np.all(seg_arr == np.asarray(seg_meta["colors"]["foot.L"]), axis=-1)
        | np.all(seg_arr == np.asarray(seg_meta["colors"]["foot.R"]), axis=-1)
    )

    # 3D anatomical anchors from the person's own mesh
    skin_v_idx = np.unique(skin_faces)
    uv_px_v = np.clip(np.round(uvs[skin_v_idx] * (size - 1)).astype(np.int64), 0, size - 1)
    head_v_idx = skin_v_idx[head_uv_seg[uv_px_v[:, 1], uv_px_v[:, 0]]]
    head_pos = pos[head_v_idx]
    head_nrm = nrm[head_v_idx]
    head_center = 0.5 * (head_pos.min(axis=0) + head_pos.max(axis=0))
    head_verts_c = head_pos - head_center[None, :]
    y_min_h, y_max_h = float(head_verts_c[:, 1].min()), float(head_verts_c[:, 1].max())
    crown_mask = head_verts_c[:, 1] > (y_max_h - 0.22 * (y_max_h - y_min_h))

    eye_v = np.unique(eye_faces)
    eye_pos = pos[eye_v]
    eye_L = eye_pos[eye_pos[:, 0] > 0].mean(axis=0)
    eye_R = eye_pos[eye_pos[:, 0] <= 0].mean(axis=0)
    eye_L_c = eye_L - head_center
    eye_R_c = eye_R - head_center
    mid_x = 0.5 * (float(eye_L[0]) + float(eye_R[0]))
    eye_y = 0.5 * (float(eye_L[1]) + float(eye_R[1]))
    eye_z = 0.5 * (float(eye_L[2]) + float(eye_R[2]))
    iod = float(abs(eye_L[0] - eye_R[0]))  # inter-ocular distance (~6.4 cm)

    # Nose tip & mouth center from mesh geometry
    mid_head = head_pos[np.abs(head_pos[:, 0] - mid_x) < 0.012]
    nose_tip = mid_head[np.argmax(mid_head[:, 2])]
    # Exact 3D lip ring: skin vertices within 5 mm of the mouth cavity
    cav_v = pos[np.unique(rigged.primitives["cavity"])]
    mouth_cav = cav_v[cav_v[:, 1] < nose_tip[1] - 0.004]
    near_mouth_skin = head_pos[(head_pos[:, 1] < nose_tip[1] - 0.002) & (head_pos[:, 2] > eye_z - 0.02)]
    d_mc = np.linalg.norm(near_mouth_skin[:, None, :] - mouth_cav[None, :, :], axis=-1).min(axis=1)
    lip_ring = near_mouth_skin[d_mc < 0.005]
    if len(lip_ring) >= 12:
        # Front-most band of the lip ring is the outer lip slit
        front_lip = lip_ring[lip_ring[:, 2] > np.percentile(lip_ring[:, 2], 45)]
        mouth_center = np.array([mid_x, float(np.median(front_lip[:, 1])), float(np.median(front_lip[:, 2]))], dtype=np.float32)
        mouth_half_w = max(0.024, 0.5 * float(lip_ring[:, 0].max() - lip_ring[:, 0].min()))
    else:
        mouth_center = np.array([mid_x, float(nose_tip[1] - 0.032), float(nose_tip[2] - 0.024)], dtype=np.float32)
        mouth_half_w = 0.026
    chin_pts = mid_head[(mid_head[:, 1] < mouth_center[1] - 0.015) & (mid_head[:, 2] > mouth_center[2] - 0.06)]
    chin_y = float(chin_pts[:, 1].min()) if len(chin_pts) else float(mouth_center[1] - 0.065)

    upper_face_mask = (pos[:, 1] > (head_center[1] - 0.35))[skin_faces].all(axis=1)
    zbuf_faces = skin_faces[upper_face_mask]
    all_verts_c = pos - head_center[None, :]

    # 1. Align all close-up reference photos to extract subject-specific measurements
    raw_views = discover_close_views(photos_dir)
    views: list[ViewData] = []
    cams: list[CameraParams] = []
    for path, yaw_deg, prio in raw_views:
        v = load_and_segment_view(path, yaw_deg, prio)
        cam = align_camera_to_view(v, head_verts_c, head_nrm, crown_mask, eye_L_c, eye_R_c)
        views.append(v)
        cams.append(cam)
        print(
            f"  aligned {v.name:22s}: yaw={math.degrees(cam.yaw):+6.1f}° "
            f"pitch={math.degrees(cam.pitch):+5.1f}° roll={math.degrees(cam.roll):+5.1f}° tz={cam.tz:.2f}m"
        )

    # 2. Rasterize UV atlas & sample lighting-invariant feature cues from aligned photos
    uv_pos, uv_nrm, uv_valid = rasterize_uv_atlas(uvs, skin_faces, pos, nrm, size)
    project_uv = uv_valid & head_uv_seg
    rel_dark, stubble_hp, ref_rgb = _sample_views_to_uv(
        views, cams, all_verts_c, zbuf_faces, uv_pos, uv_nrm, head_center, project_uv, size
    )

    # Shorthand 3D coordinates per UV texel
    px = uv_pos[..., 0] - mid_x
    py = uv_pos[..., 1]
    pz = uv_pos[..., 2]
    ax = np.abs(px)

    # -----------------------------------------------------------------------
    # Measure clean subject colors (base skin, lip pigment ratio, hair color)
    # -----------------------------------------------------------------------
    # Clean forehead + upper cheek patch (lit, hair-free, stubble-free)
    clean_skin_zone = (
        project_uv
        & (ref_rgb.sum(axis=-1) > 0.15)
        & (pz > eye_z - 0.02)
        & (
            ((py > eye_y + 0.022) & (py < eye_y + 0.055) & (ax < 0.045))  # forehead
            | ((py > nose_tip[1] - 0.005) & (py < eye_y - 0.015) & (ax > 0.025) & (ax < 0.062))  # upper cheeks
        )
    )
    if clean_skin_zone.sum() > 200:
        skin_samples = ref_rgb[clean_skin_zone]
        lum_s = 0.299 * skin_samples[:, 0] + 0.587 * skin_samples[:, 1] + 0.114 * skin_samples[:, 2]
        # Take upper-middle percentiles (55..85%) so we get the true well-lit albedo, not shaded creases
        lit_keep = (lum_s >= np.percentile(lum_s, 55)) & (lum_s <= np.percentile(lum_s, 88))
        base_skin = np.median(skin_samples[lit_keep], axis=0).astype(np.float32)
    else:
        base_skin = np.array([0.55, 0.39, 0.32], dtype=np.float32)
    # Gentle lift so albedo sits in proper PBR range (not overly dark under Three.js lighting)
    base_lum = float(0.299 * base_skin[0] + 0.587 * base_skin[1] + 0.114 * base_skin[2])
    if base_lum < 0.42:
        base_skin = np.clip(base_skin * (0.44 / max(base_lum, 0.08)), 0.0, 0.85)

    # Measure hair pigment (dark charcoal-brown, lifted slightly from pure black so PBR specular works)
    hair_px = np.concatenate([v.rgb[v.hair_mask] for v in views if v.hair_mask.sum() > 100], axis=0)
    if len(hair_px) > 100:
        hair_col = np.clip(np.percentile(hair_px, 35, axis=0), 0.05, 0.14).astype(np.float32)
    else:
        hair_col = np.array([0.08, 0.07, 0.07], dtype=np.float32)

    # Measure lip pigment relative to adjacent cheek skin (lighting cancels out in the ratio!)
    lip_sample_zone = (
        project_uv
        & (ref_rgb.sum(axis=-1) > 0.15)
        & (ax < mouth_half_w * 0.72)
        & (np.abs(py - mouth_center[1]) < 0.010)
        & (pz > mouth_center[2] + 0.015)
    )
    around_lip_zone = (
        project_uv
        & (ref_rgb.sum(axis=-1) > 0.15)
        & (ax > mouth_half_w * 1.1) & (ax < mouth_half_w * 2.0)
        & (np.abs(py - mouth_center[1]) < 0.018)
        & (pz > mouth_center[2])
    )
    # Natural understated lip pigment derived from base_skin (subtle rosy-brown, not lipstick)
    lip_col = np.clip(base_skin * np.array([0.95, 0.80, 0.82], dtype=np.float32), 0.05, 0.85).astype(np.float32)
    if lip_sample_zone.sum() > 40 and around_lip_zone.sum() > 40:
        lip_raw = np.median(ref_rgb[lip_sample_zone], axis=0)
        adj_raw = np.median(ref_rgb[around_lip_zone], axis=0)
        lip_ratio = np.clip(lip_raw / np.maximum(adj_raw, 0.08), [0.85, 0.76, 0.78], [1.06, 0.94, 0.95])
        measured_lip = np.clip(base_skin * lip_ratio, 0.05, 0.85).astype(np.float32)
        lip_col = (0.55 * lip_col + 0.45 * measured_lip).astype(np.float32)

    print(
        f"  measured palette: base_skin=#{int(base_skin[0]*255):02x}{int(base_skin[1]*255):02x}{int(base_skin[2]*255):02x}, "
        f"lips=#{int(lip_col[0]*255):02x}{int(lip_col[1]*255):02x}{int(lip_col[2]*255):02x}, "
        f"hair=#{int(hair_col[0]*255):02x}{int(hair_col[1]*255):02x}{int(hair_col[2]*255):02x}"
    )

    # -----------------------------------------------------------------------
    # LAYER 0: Clean, lighting-free base skin + high-res organic pores (bald scalp!)
    # -----------------------------------------------------------------------
    albedo = np.broadcast_to(base_skin[None, None, :], (size, size, 3)).copy()
    rough = np.full((size, size), 0.58, dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)
    r_scale = max(1, size // 1024)  # scales blur radii cleanly between 1024 and 2048

    # Multi-scale organic skin variation (macro melanin mottling + fine 2048px pore dimples)
    mottle_warm = _fbm_noise(size, size, seed=11, octaves=((16, 0.5), (48, 0.35), (128, 0.15)))
    mottle_cool = _fbm_noise(size, size, seed=23, octaves=((24, 0.5), (64, 0.35), (192, 0.15)))
    fine_hi = min(size, 1536)
    pores = _fbm_noise(size, size, seed=37, octaves=((256, 0.25), (512, 0.35), (1024, 0.25), (fine_hi, 0.15)))
    # Sharp micro-pore pits (subtle negative dimples, stronger on nose/cheeks/forehead)
    pore_pits = np.clip(-pores - 0.32, 0.0, 1.0)

    albedo[..., 0] *= 1.0 + 0.022 * mottle_warm + 0.012 * pores - 0.020 * pore_pits
    albedo[..., 1] *= 1.0 + 0.016 * mottle_warm - 0.008 * mottle_cool + 0.012 * pores - 0.022 * pore_pits
    albedo[..., 2] *= 1.0 + 0.012 * mottle_warm + 0.012 * mottle_cool + 0.012 * pores - 0.020 * pore_pits
    pore_zone = np.where(head_uv_seg, 1.0, 0.55)
    height += (pores * 0.20 - pore_pits * 0.38) * pore_zone

    # Gentle, lighting-free anatomical hemoglobin / skin-thickness zones (symmetric)
    cheek_flush = (
        np.exp(-0.5 * (((ax - 0.042) / 0.028) ** 2 + ((py - (nose_tip[1] + 0.008)) / 0.025) ** 2))
        * (pz > eye_z - 0.03) * head_uv_seg
    )
    nose_flush = (
        np.exp(-0.5 * ((ax / 0.020) ** 2 + ((py - nose_tip[1]) / 0.022) ** 2))
        * (pz > nose_tip[2] - 0.04) * head_uv_seg
    )
    ear_flush = (
        np.exp(-0.5 * (((ax - 0.082) / 0.020) ** 2 + ((py - (eye_y - 0.025)) / 0.032) ** 2))
        * (pz < eye_z - 0.03) * head_uv_seg
    )
    flush = np.clip(cheek_flush * 0.55 + nose_flush * 0.55 + ear_flush * 0.42, 0.0, 0.75)
    albedo[..., 0] *= 1.0 + 0.048 * flush
    albedo[..., 1] *= 1.0 - 0.022 * flush
    albedo[..., 2] *= 1.0 - 0.026 * flush

    # Very subtle natural orbital skin-thinness / warmth around eye sockets (NOT harsh shadow)
    under_eye = (
        np.exp(-0.5 * (((ax - iod * 0.50) / (iod * 0.28)) ** 2 + ((py - (eye_y - 0.012)) / 0.008) ** 2))
        * (pz > eye_z - 0.012) * head_uv_seg
    )
    upper_lid_crease = (
        np.exp(-0.5 * (((ax - iod * 0.50) / (iod * 0.26)) ** 2 + ((py - (eye_y + 0.0075)) / 0.0032) ** 2))
        * (pz > eye_z - 0.008) * head_uv_seg
    )
    albedo *= 1.0 - 0.055 * under_eye[..., None] - 0.095 * upper_lid_crease[..., None]

    # Slight warmer/paler palms & soles
    albedo[hand_uv_seg | foot_uv_seg] *= np.array([1.02, 0.99, 0.98], dtype=np.float32)

    # T-zone (forehead center + nose bridge/tip) slightly lower roughness (~0.45)
    t_zone = (
        (
            np.exp(-0.5 * ((ax / 0.035) ** 2 + ((py - (eye_y + 0.042)) / 0.024) ** 2))
            + np.exp(-0.5 * ((ax / 0.016) ** 2 + ((py - (nose_tip[1] + 0.015)) / 0.032) ** 2))
        )
        * (pz > eye_z - 0.01) * head_uv_seg
    )
    rough -= 0.11 * np.clip(t_zone, 0.0, 1.0)

    # -----------------------------------------------------------------------
    # LAYER 1: Lips (3D geometry-aligned vermilion border, lip parting line, creases)
    # -----------------------------------------------------------------------
    lip_x = ax / (mouth_half_w * 1.06)
    cupid_dip = 0.0018 * np.exp(-0.5 * (ax / 0.006) ** 2)
    upper_h = (0.0085 - cupid_dip) * np.sqrt(np.clip(1.0 - lip_x ** 2, 0.0, 1.0))
    lower_h = 0.0115 * np.sqrt(np.clip(1.0 - lip_x ** 2, 0.0, 1.0))
    dy_lip = py - (mouth_center[1] - 0.0015)
    lip_r = np.where(dy_lip >= 0, dy_lip / np.maximum(upper_h, 1e-4), -dy_lip / np.maximum(lower_h, 1e-4))
    lip_front = (pz > mouth_center[2] - 0.016) & (lip_x < 1.04) & head_uv_seg
    lip_alpha = np.where(lip_front, np.clip((1.10 - lip_r) / 0.36, 0.0, 1.0), 0.0).astype(np.float32)
    lip_alpha = _box_blur(lip_alpha, radius=2 * r_scale, passes=2)

    # Subtle lip parting line right along the closed mouth slit for crisp 3D mouth definition
    lip_slit = (
        np.exp(-0.5 * (dy_lip / 0.0016) ** 2)
        * np.clip((1.02 - lip_x) / 0.12, 0.0, 1.0)
        * lip_front
    )
    upper_tint = np.where(dy_lip >= 0, 0.92, 1.04)[..., None]
    lip_layer_col = np.clip(lip_col[None, None, :] * upper_tint, 0.0, 1.0)
    lip_creases = np.sin(px * 1200.0 + mottle_warm * 2.8) * 0.5 + 0.3 * np.sin(px * 2200.0 - mottle_cool * 2.0)
    lip_w = lip_alpha * 0.82
    albedo = albedo * (1.0 - lip_w[..., None]) + lip_layer_col * (1.0 + 0.025 * lip_creases[..., None]) * lip_w[..., None]
    albedo *= 1.0 - 0.24 * lip_slit[..., None]
    rough = rough * (1.0 - lip_alpha) + 0.36 * lip_alpha
    height += lip_creases * lip_alpha * 0.28 - lip_slit * 0.35

    # -----------------------------------------------------------------------
    # LAYER 2: Dense, Crisp Eyebrows (dense dark undercoat + 2048px hair strands)
    # -----------------------------------------------------------------------
    brow_zone = (
        head_uv_seg
        & (pz > eye_z - 0.012)
        & (ax > iod * 0.13) & (ax < iod * 0.96)
        & (py > eye_y + 0.007) & (py < eye_y + 0.031)
    )
    brow_raw = np.where(brow_zone, np.clip((rel_dark - 0.10) / 0.26, 0.0, 1.0), 0.0).astype(np.float32)
    brow_sym = _symmetrize_3d_map(brow_raw, uv_pos, brow_zone, mid_x, blend=0.85)
    brow_soft = _box_blur(brow_sym, radius=2 * r_scale, passes=2)

    # Full, natural male brow arch: thicker inner head, gentle upward arch, clean outer taper
    t_brow = np.clip((ax - iod * 0.15) / (iod * 0.78), 0.0, 1.0)  # 0 at inner head -> 1 at outer tail
    arch_y = (eye_y + 0.0155) + 0.0044 * np.sin(np.power(t_brow, 0.82) * math.pi)
    brow_half_h = 0.0066 * (1.0 - 0.54 * (t_brow ** 1.65))  # thicker medially, tapers cleanly at tail
    inner_fade = np.clip((ax - iod * 0.14) / (iod * 0.07), 0.0, 1.0)
    outer_fade = np.clip((iod * 0.96 - ax) / (iod * 0.14), 0.0, 1.0)
    v_dist = np.abs(py - arch_y) / np.maximum(brow_half_h, 1e-4)
    brow_arch_mask = np.clip((1.15 - v_dist) / 0.42, 0.0, 1.0) * inner_fade * outer_fade
    brow_arch_mask *= (pz > eye_z - 0.005) & head_uv_seg
    brow_arch_mask = _box_blur(brow_arch_mask.astype(np.float32), radius=2 * r_scale, passes=2)

    # Fuse photo-extracted density with the crisp anatomical arch so brows are full & dense
    brow_core = np.clip(brow_arch_mask * (0.78 + 0.45 * brow_soft), 0.0, 1.0)

    # Fine high-resolution directional hair strands sweeping along the brow arch
    strand_ang = np.where(t_brow < 0.25, ax * 1400.0 - (py - eye_y) * 320.0, ax * 520.0 - (py - eye_y) * 1150.0)
    strand_noise = _fbm_noise(size, size, seed=53, octaves=((384, 0.35), (768, 0.40), (fine_hi, 0.25)))
    brow_strands = np.clip(0.55 + 0.45 * np.sin(strand_ang + strand_noise * 4.5), 0.0, 1.0)

    # Sub-layer 2a (dense dark undercoat) + Sub-layer 2b (crisp individual strands)
    brow_undercoat = np.clip(brow_core * 0.78, 0.0, 0.82)
    brow_hair_top = np.clip(brow_core * (0.45 + 0.65 * brow_strands), 0.0, 0.96)
    brow_alpha = np.clip(np.maximum(brow_undercoat, brow_hair_top), 0.0, 0.96).astype(np.float32)

    brow_col_base = hair_col * 1.15
    brow_col_strand = hair_col * 0.85
    brow_col = brow_col_base[None, None, :] * (1.0 - brow_strands[..., None] * 0.5) + brow_col_strand[None, None, :] * (brow_strands[..., None] * 0.5)
    albedo = albedo * (1.0 - brow_alpha[..., None]) + brow_col * brow_alpha[..., None]
    rough = rough * (1.0 - brow_alpha) + 0.86 * brow_alpha
    height += brow_alpha * (0.30 + 0.35 * brow_strands)

    # -----------------------------------------------------------------------
    # LAYER 3: Facial Hair / Beard Stubble & Mustache (crisp 2048px follicles)
    # -----------------------------------------------------------------------
    cheek_slope_y = (mouth_center[1] + 0.016) + 0.28 * np.clip(ax - 0.025, 0.0, 0.06)
    in_mustache = (
        (ax < mouth_half_w * 1.45)
        & (py > mouth_center[1] + 0.004)
        & (py < nose_tip[1] - 0.006)
        & (pz > mouth_center[2] - 0.022)
    )
    in_beard = (
        (py < cheek_slope_y)
        & (py > chin_y - 0.022)
        & (pz > head_center[2] - 0.012)
        & (ax < 0.078)
    )
    beard_zone = head_uv_seg & (in_beard | in_mustache) & (lip_alpha < 0.12) & (py > chin_y - 0.024)

    stubble_cue = np.where(
        beard_zone,
        np.clip(stubble_hp * 0.80 + np.clip((rel_dark - 0.08) / 0.32, 0.0, 1.0) * 0.45, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    stubble_sym = _symmetrize_3d_map(stubble_cue, uv_pos, beard_zone, mid_x, blend=0.85)
    stubble_env = _box_blur(stubble_sym, radius=7 * r_scale, passes=2)
    if stubble_env[beard_zone].size > 100 and np.percentile(stubble_env[beard_zone], 85) > 0.10:
        s_scale = float(np.percentile(stubble_env[beard_zone], 92))
        stubble_env = np.clip((stubble_env - 0.06 * s_scale) / max(0.78 * s_scale, 0.12), 0.0, 1.0)
    must_smooth = np.exp(-0.5 * ((ax / (mouth_half_w * 1.15)) ** 2 + ((py - (mouth_center[1] + 0.011)) / 0.0065) ** 2))
    must_smooth *= (pz > mouth_center[2] - 0.020) & (py < nose_tip[1] - 0.006) & head_uv_seg
    stubble_env = np.maximum(stubble_env, must_smooth * 0.78)

    neck_fade = np.clip((py - (chin_y - 0.020)) / 0.022, 0.0, 1.0)
    cheek_fade = np.clip((cheek_slope_y - py) / 0.020, 0.0, 1.0)
    env_mask = np.where(in_mustache, np.clip((nose_tip[1] - 0.005 - py) / 0.006, 0.0, 1.0), neck_fade * cheek_fade)
    env_mask *= (1.0 - lip_alpha) * (pz > head_center[2] - 0.014)
    stubble_cov = np.clip(stubble_env * env_mask, 0.0, 1.0) * head_uv_seg * (py > chin_y - 0.016)
    stubble_cov = _box_blur(stubble_cov, radius=2 * r_scale, passes=1) * (pz > head_center[2] - 0.010)

    # Crisp 2048px stubble follicles (sharp tiny hair roots, slightly denser on mustache & chin)
    rng = np.random.default_rng(71)
    fine_dots = rng.uniform(0.0, 1.0, (size, size)).astype(np.float32)
    follicles = np.clip((fine_dots - 0.56) / 0.24, 0.0, 1.0)
    follicles = _box_blur(follicles, radius=1, passes=1)
    stubble_base_alpha = stubble_cov * 0.22
    stubble_dot_alpha = stubble_cov * follicles * 0.44
    stubble_total = np.clip(stubble_base_alpha + stubble_dot_alpha, 0.0, 0.56)

    chin_fleck_zone = (ax < 0.024) & (py < mouth_center[1] - 0.016) & (py > chin_y - 0.004) & (pz > mouth_center[2] - 0.02)
    gray_flecks = (rng.uniform(0.0, 1.0, (size, size)) > 0.975) & chin_fleck_zone & (stubble_cov > 0.40)
    beard_col = np.broadcast_to((hair_col * 1.30)[None, None, :], (size, size, 3)).copy()
    beard_col[gray_flecks] = np.array([0.34, 0.32, 0.31], dtype=np.float32)

    albedo = albedo * (1.0 - stubble_total[..., None]) + beard_col * stubble_total[..., None]
    rough = rough * (1.0 - stubble_cov * 0.72) + 0.82 * (stubble_cov * 0.72)
    height += stubble_dot_alpha * 0.45

    # -----------------------------------------------------------------------
    # LAYER 4: Crisp Upper/Lower Lash Line & Inner Eye Corner (clean eyelids!)
    # -----------------------------------------------------------------------
    eye_cav_L = cav_v[(cav_v[:, 1] > nose_tip[1]) & (cav_v[:, 0] > mid_x)]
    eye_cav_R = cav_v[(cav_v[:, 1] > nose_tip[1]) & (cav_v[:, 0] <= mid_x)]
    lash_alpha = np.zeros((size, size), dtype=np.float32)
    for ec in (eye_cav_L, eye_cav_R):
        if len(ec) < 10:
            continue
        front_ec = ec[ec[:, 2] > np.percentile(ec[:, 2], 78)]
        ecx, ecy, ecz = front_ec.mean(axis=0)
        near_eye = head_uv_seg & (np.abs(uv_pos[..., 0] - ecx) < 0.028) & (np.abs(uv_pos[..., 1] - ecy) < 0.018) & (pz > ecz - 0.012)
        ny_i, nx_i = np.nonzero(near_eye)
        if len(nx_i):
            d_rim = np.linalg.norm(uv_pos[ny_i, nx_i, None, :] - front_ec[None, :, :], axis=-1).min(axis=1)
            # Fuller upper lash line (~0.72), softer lower lash line (~0.38)
            is_upper = uv_pos[ny_i, nx_i, 1] >= ecy - 0.001
            peak = np.where(is_upper, 0.72, 0.38)
            reach = np.where(is_upper, 0.0046, 0.0034)
            la = np.clip((reach - d_rim) / 0.0024, 0.0, 1.0) * peak
            lash_alpha[ny_i, nx_i] = np.maximum(lash_alpha[ny_i, nx_i], la)

    lash_alpha = _box_blur(lash_alpha, radius=r_scale, passes=1)
    albedo = albedo * (1.0 - lash_alpha[..., None]) + (hair_col * 0.95)[None, None, :] * lash_alpha[..., None]
    rough = rough * (1.0 - lash_alpha * 0.6) + 0.80 * (lash_alpha * 0.6)

    # -----------------------------------------------------------------------
    # Finalize: UV gutter dilation + PBR Roughness & Normal Maps
    # -----------------------------------------------------------------------
    albedo = np.clip(albedo, 0.0, 1.0)
    albedo = _dilate_uv_gutters(albedo, uv_valid, radius=12)

    rough = np.clip(rough, 0.32, 0.90)
    rough_rgb = _dilate_uv_gutters(np.repeat(rough[:, :, None], 3, axis=2), uv_valid, radius=10)
    rough_u8 = np.clip(rough_rgb[:, :, 0] * 255.0, 0, 255).astype(np.uint8)

    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5
    strength = 1.6
    nx_n, ny_n, nz_n = -gx * strength, -gy * strength, np.ones_like(height)
    inv_l = 1.0 / np.sqrt(nx_n * nx_n + ny_n * ny_n + nz_n * nz_n)
    nrm_map = np.stack([nx_n * inv_l * 0.5 + 0.5, ny_n * inv_l * 0.5 + 0.5, nz_n * inv_l * 0.5 + 0.5], axis=-1)
    nrm_map = _dilate_uv_gutters(nrm_map, uv_valid, radius=10)
    nrm_u8 = np.clip(nrm_map * 255.0, 0, 255).astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    albedo_path = out_dir / "skin_albedo.jpg"
    rough_path = out_dir / "skin_roughness.png"
    nrm_path = out_dir / "skin_normal.jpg"

    Image.fromarray(np.clip(albedo * 255.0, 0, 255).astype(np.uint8)).save(
        albedo_path, format="JPEG", quality=92, optimize=True
    )
    Image.fromarray(rough_u8, mode="L").save(rough_path, format="PNG", optimize=True)
    Image.fromarray(nrm_u8, mode="RGB").save(nrm_path, format="JPEG", quality=90, optimize=True)

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        # Save individual extracted feature layers & a 3D lit preview of the textured head!
        Image.fromarray(np.clip(brow_alpha * 255, 0, 255).astype(np.uint8), mode="L").save(debug_dir / "layer_brows.png")
        Image.fromarray(np.clip(stubble_total * 255, 0, 255).astype(np.uint8), mode="L").save(debug_dir / "layer_stubble.png")
        Image.fromarray(np.clip(lip_alpha * 255, 0, 255).astype(np.uint8), mode="L").save(debug_dir / "layer_lips.png")
        eye_tex_arr = np.asarray(Image.open(io.BytesIO(rigged.materials["eye"]["base_color_img"])).convert("RGB"), dtype=np.float32) / 255.0
        _render_head_preview(
            debug_dir / "preview_head_3d.jpg",
            pos, nrm, uvs, skin_faces, eye_faces, eye_tex_arr,
            albedo, head_center,
        )

    return {"albedo": albedo_path, "roughness": rough_path, "normal": nrm_path}


def _render_head_preview(
    out_path: Path,
    pos: np.ndarray,
    nrm: np.ndarray,
    uvs: np.ndarray,
    skin_faces: np.ndarray,
    eye_faces: np.ndarray,
    eye_tex: np.ndarray,
    albedo: np.ndarray,
    head_center: np.ndarray,
) -> None:
    """Software-render a clean studio-lit 3-view (front, 3/4, profile) preview of the textured head & eyes."""
    h, w = 520, 420
    tex_h, tex_w, _ = albedo.shape
    et_h, et_w, _ = eye_tex.shape
    pts_c = pos - head_center[None, :]
    upper = (pos[:, 1] > head_center[1] - 0.24)
    sf = skin_faces[upper[skin_faces].all(axis=1)]
    ef = eye_faces[upper[eye_faces].all(axis=1)]

    # Soft studio key + fill + ambient light in camera space
    key_dir = np.array([0.40, 0.45, 0.80], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.55, 0.15, 0.82], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    panels: list[np.ndarray] = []
    for yaw_deg in (0.0, -35.0, -80.0):
        cam = CameraParams(yaw=math.radians(yaw_deg), pitch=0.0, roll=0.0, focal=1.7, tx=0.0, ty=-0.015, tz=0.62)
        with torch.no_grad():
            u_t, v_t, z_t = _project_points_t(
                torch.from_numpy(pts_c).float(),
                torch.tensor(cam.yaw), torch.tensor(cam.pitch), torch.tensor(cam.roll),
                torch.tensor(cam.focal), torch.tensor(cam.tx), torch.tensor(cam.ty), torch.tensor(cam.tz),
                h, w,
            )
            R = _rotation_matrix_t(torch.tensor(cam.yaw), torch.tensor(cam.pitch), torch.tensor(cam.roll)).numpy()
        u, v, z = u_t.numpy(), v_t.numpy(), z_t.numpy()
        n_cam = nrm @ R.T

        img = np.full((h, w, 3), 0.88, dtype=np.float32)
        zbuf = np.full((h, w), np.inf, dtype=np.float32)

        for faces_grp, is_eye in ((sf, False), (ef, True)):
            p0 = np.stack([u[faces_grp[:, 0]], v[faces_grp[:, 0]]], axis=-1)
            p1 = np.stack([u[faces_grp[:, 1]], v[faces_grp[:, 1]]], axis=-1)
            p2 = np.stack([u[faces_grp[:, 2]], v[faces_grp[:, 2]]], axis=-1)
            v0, v1 = p1 - p0, p2 - p0
            denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
            x0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
            x1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
            y0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
            y1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
            for fi in range(len(faces_grp)):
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
                f0, f1, f2 = faces_grp[fi]
                bw0, bw1, bw2 = w0[iy, ix], w1[iy, ix], w2[iy, ix]
                zz = bw0 * z[f0] + bw1 * z[f1] + bw2 * z[f2]
                closer = zz < zbuf[py_i, px_i]
                if not closer.any():
                    continue
                py_i, px_i, zz = py_i[closer], px_i[closer], zz[closer]
                bw0, bw1, bw2 = bw0[closer, None], bw1[closer, None], bw2[closer, None]
                zbuf[py_i, px_i] = zz
                nn = bw0 * n_cam[f0] + bw1 * n_cam[f1] + bw2 * n_cam[f2]
                nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-8)
                diff = 0.34 + 0.58 * np.clip(nn @ key_dir, 0.0, 1.0) + 0.22 * np.clip(nn @ fill_dir, 0.0, 1.0)
                if is_eye:
                    uv_p = bw0 * uvs[f0] + bw1 * uvs[f1] + bw2 * uvs[f2]
                    tu = np.clip(np.round(uv_p[:, 0] * (et_w - 1)).astype(np.int32), 0, et_w - 1)
                    tv = np.clip(np.round(uv_p[:, 1] * (et_h - 1)).astype(np.int32), 0, et_h - 1)
                    col = eye_tex[tv, tu]
                    # Subtle corneal catchlight specular from key light
                    half_v = key_dir + np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    half_v /= np.linalg.norm(half_v)
                    spec = (np.clip(nn @ half_v, 0.0, 1.0) ** 48.0) * 0.85
                    img[py_i, px_i] = np.clip(col * diff[:, None] + spec[:, None], 0.0, 1.0)
                else:
                    uv_p = bw0 * uvs[f0] + bw1 * uvs[f1] + bw2 * uvs[f2]
                    tu = np.clip(np.round(uv_p[:, 0] * (tex_w - 1)).astype(np.int32), 0, tex_w - 1)
                    tv = np.clip(np.round(uv_p[:, 1] * (tex_h - 1)).astype(np.int32), 0, tex_h - 1)
                    col = albedo[tv, tu]
                    img[py_i, px_i] = np.clip(col * diff[:, None], 0.0, 1.0)
        panels.append(img)

    strip = np.concatenate(panels, axis=1)
    Image.fromarray(np.clip(strip * 255.0, 0, 255).astype(np.uint8)).save(out_path, format="JPEG", quality=92)
