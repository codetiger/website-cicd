"""Multi-view 2D facial landmark (MediaPipe) + profile silhouette fitting via ParamSpace.

Fits Anny's facial `shape` parameters directly to the 5 close-up reference photos:
  1. Renders the neutral Anny template head and runs MediaPipe FaceLandmarker on it to
     automatically map ~130 core MediaPipe facial landmarks (eyes, brows, nose bridge/tip/
     nostrils, outer/inner lips, chin, jawline, cheeks) to exact Anny vertex indices.
  2. Runs MediaPipe FaceLandmarker on the frontal & 3/4 reference photos (`02`, `03`, `04`)
     and extracts clean skin silhouettes on all 5 views (including side profiles `01`, `05`).
  3. Jointly optimizes shared facial `shape` parameters + 5 per-view cameras via PyTorch
     gradients (`ParamSpace`), combining:
       - 2D landmark reprojection loss on frontal & 3/4 views (`02`, `03`, `04`)
       - 2D profile silhouette SDF/contour loss on side profiles (`01`, `05`) for exact Z-depth
       - Left/right symmetry & anatomical L2 regularization.
"""
from __future__ import annotations

import math
import os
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
from .texture import (
    CameraParams,
    ViewData,
    _erode,
    _project_points_t,
    _rotation_matrix_t,
    _signed_distance_field,
    align_camera_to_view,
    discover_close_views,
    load_and_segment_view,
)

# Facial shape parameter prefixes to optimize (keeps cranium height, body, waist, limbs untouched)
PHOTO_FIT_PREFIXES = (
    "head-scale-horiz-",
    "head-scale-depth-",
    "head-fat-",
    "forehead-temple-",
    "forehead-trans-",
    "eyebrows-",
    "l-eye-",
    "r-eye-",
    "nose-",
    "l-cheek-",
    "r-cheek-",
    "mouth-",
    "chin-",
    "l-ear-",
    "r-ear-",
    "neck-",
    "measure-neck-",
)

# Curated MediaPipe 468-landmark subsets with relative fitting weights:
# (indices, weight, is_contour)
MP_EYES = [
    33, 133, 160, 159, 158, 144, 145, 153, 246, 161, 163, 7, 173, 157, 154, 155,  # right eye
    362, 263, 387, 386, 385, 373, 374, 380, 466, 388, 390, 249, 398, 384, 381, 382,  # left eye
]
MP_BROWS = [
    70, 63, 105, 66, 107, 46, 53, 52, 65, 55,  # right brow
    300, 293, 334, 296, 336, 276, 283, 282, 295, 285,  # left brow
]
MP_NOSE = [
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,  # dorsum, tip, subnasale
    98, 97, 326, 327, 48, 115, 220, 45, 278, 344, 440, 275, 129, 358, 64, 294,  # nostrils & wings
]
MP_LIPS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,  # outer upper lip
    375, 321, 405, 314, 17, 84, 181, 91, 146,  # outer lower lip
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,  # inner lips
]
MP_JAW_CHIN = [
    152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454,  # chin -> left jaw
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234,  # chin -> right jaw
    199, 175, 200, 18,  # chin front
]
MP_CHEEKS_FOREHEAD = [
    50, 101, 118, 117, 123, 205, 206, 207, 187,  # right cheek
    280, 330, 347, 346, 352, 425, 426, 427, 411,  # left cheek
    10, 151, 9, 109, 338, 67, 297,  # forehead
]


def _default_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "out" / "face_landmarker.task"


def _create_landmarker(model_path: Path):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp")
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision

    if not model_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe FaceLandmarker model not found at {model_path}. "
            "Download face_landmarker.task from https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        )
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def _detect_landmarks_rgb(detector, rgb_u8: np.ndarray) -> np.ndarray | None:
    """Detect 478 MediaPipe landmarks in pixel coordinates (u, v) on an RGB uint8 image."""
    import mediapipe as mp

    h, w, _ = rgb_u8.shape
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
    res = detector.detect(mp_img)
    if not res.face_landmarks:
        return None
    lms = res.face_landmarks[0]
    pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
    return pts


def _render_template_and_map_landmarks(
    detector,
    v_template: np.ndarray,
    faces: np.ndarray,
    head_v: np.ndarray,
    eye_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the neutral Anny template frontally, run MediaPipe on it, and map landmarks -> Anny vertex IDs.

    Returns (mp_indices, anny_vertex_indices, weights) for all matched core landmarks.
    """
    h, w = 720, 600
    hp = v_template[head_v]
    head_center = 0.5 * (hp.min(0) + hp.max(0))
    pts_c = v_template - head_center[None, :]
    nrm = vertex_normals(v_template, faces).astype(np.float32)
    upper = v_template[:, 1] > head_center[1] - 0.24
    hf = faces[upper[faces].all(axis=1)]

    # Render clean frontal view with studio lighting + dark irises so MediaPipe detects every landmark accurately
    cam = CameraParams(yaw=0.0, pitch=0.0, roll=0.0, focal=1.8, tx=0.0, ty=-0.01, tz=0.60)
    with torch.no_grad():
        u_t, v_t, z_t = _project_points_t(
            torch.from_numpy(pts_c).float(),
            torch.tensor(cam.yaw), torch.tensor(cam.pitch), torch.tensor(cam.roll),
            torch.tensor(cam.focal), torch.tensor(cam.tx), torch.tensor(cam.ty), torch.tensor(cam.tz),
            h, w,
        )
    u, v, z = u_t.numpy(), v_t.numpy(), z_t.numpy()

    img = np.full((h, w, 3), 0.90, dtype=np.float32)
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    vid_buf = np.full((h, w), -1, dtype=np.int32)
    eye_set = set(eye_v.tolist())
    eye_mask_v = np.zeros(len(v_template), dtype=bool)
    eye_mask_v[eye_v] = True
    # Mark iris center on eyeball so MediaPipe sees dark eyes clearly
    eye_L = v_template[eye_v][v_template[eye_v, 0] > 0]
    eye_R = v_template[eye_v][v_template[eye_v, 0] <= 0]
    cL = 0.5 * (eye_L.min(0) + eye_L.max(0))
    cR = 0.5 * (eye_R.min(0) + eye_R.max(0))

    ld = np.array([0.25, 0.35, 0.90], dtype=np.float32)
    ld /= np.linalg.norm(ld)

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
        closer = zz < zbuf[py_i, px_i]
        if not closer.any():
            continue
        py_i, px_i, zz = py_i[closer], px_i[closer], zz[closer]
        bw0, bw1, bw2 = bw0[closer], bw1[closer], bw2[closer]
        zbuf[py_i, px_i] = zz
        # Nearest vertex of this triangle for each pixel
        best_slot = np.argmax(np.stack([bw0, bw1, bw2], axis=-1), axis=-1)
        f_arr = np.array([f0, f1, f2], dtype=np.int32)
        vid_buf[py_i, px_i] = f_arr[best_slot]

        nn = bw0[:, None] * nrm[f0] + bw1[:, None] * nrm[f1] + bw2[:, None] * nrm[f2]
        nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), 1e-8)
        shade = 0.30 + 0.70 * np.clip(nn @ ld, 0.0, 1.0)
        if f0 in eye_set:
            pos_p = bw0[:, None] * v_template[f0] + bw1[:, None] * v_template[f1] + bw2[:, None] * v_template[f2]
            ctr = cL if pos_p[0, 0] > 0 else cR
            dist_iris = np.linalg.norm(pos_p[:, :2] - ctr[:2], axis=1)
            col = np.where(dist_iris[:, None] < 0.006, np.array([0.08, 0.05, 0.04]), np.array([0.92, 0.90, 0.88]))
        else:
            col = np.array([0.65, 0.50, 0.44], dtype=np.float32)[None, :]
        img[py_i, px_i] = np.clip(col * shade[:, None], 0.0, 1.0)

    rgb_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    tmpl_lms = _detect_landmarks_rgb(detector, rgb_u8)
    if tmpl_lms is None:
        raise RuntimeError("MediaPipe failed to detect face on rendered Anny template")

    # Map curated landmark groups to their exact visible Anny vertex index
    groups = [
        (MP_EYES, 2.8),
        (MP_NOSE, 2.8),
        (MP_LIPS, 2.5),
        (MP_BROWS, 1.6),
        (MP_JAW_CHIN, 1.5),
        (MP_CHEEKS_FOREHEAD, 1.0),
    ]
    mp_ids: list[int] = []
    anny_ids: list[int] = []
    weights: list[float] = []
    seen: set[int] = set()
    for idxs, wt in groups:
        for mi in idxs:
            if mi in seen:
                continue
            seen.add(mi)
            lx, ly = int(round(tmpl_lms[mi, 0])), int(round(tmpl_lms[mi, 1]))
            if not (2 <= lx < w - 2 and 2 <= ly < h - 2):
                continue
            # Search tiny 5x5 patch around (lx, ly) for a valid non-eye head vertex
            patch = vid_buf[ly - 2 : ly + 3, lx - 2 : lx + 3].ravel()
            valid_v = [int(vv) for vv in patch if vv >= 0 and vv not in eye_set]
            if not valid_v:
                continue
            # Pick vertex whose projected (u, v) is closest to exact (tmpl_lms[mi])
            best_v = min(valid_v, key=lambda vv: (u[vv] - tmpl_lms[mi, 0]) ** 2 + (v[vv] - tmpl_lms[mi, 1]) ** 2)
            mp_ids.append(mi)
            anny_ids.append(best_v)
            weights.append(wt)

    return np.array(mp_ids, dtype=np.int64), np.array(anny_ids, dtype=np.int64), np.array(weights, dtype=np.float32)


# ---------------------------------------------------------------------------
# Main multi-view photo fitting entry point
# ---------------------------------------------------------------------------

def fit_face_photos(
    person: Person,
    photos_dir: Path,
    model_path: Path | None = None,
    write_yaml: bool = False,
    debug_dir: Path | None = None,
) -> dict:
    """Fit Anny's facial `shape` parameters jointly to MediaPipe 2D landmarks & side-profile silhouettes."""
    from anny.face_segmentation import get_face_segmentation_mask

    detector = _create_landmarker(model_path or _default_model_path())
    model = load_model(person.rig)
    space = ParamSpace(model)
    x0 = space.vector(person.values)
    faces = model.faces.cpu().numpy()

    # Build neutral-face template (keep body/phenotype from person, zero facial shape) for clean landmark mapping
    face_param_idx: list[int] = []
    sym_pairs: list[tuple[int, int]] = []
    by_name: dict[str, int] = {}
    offset = 0
    for e in space.entries:
        if e.section == "shape" and e.name.startswith(PHOTO_FIT_PREFIXES):
            face_param_idx.append(offset)
            by_name[e.name] = offset
        offset += e.size
    for name, il in by_name.items():
        if name.startswith("l-"):
            rn = "r-" + name[2:]
            if rn in by_name:
                sym_pairs.append((il, by_name[rn]))
    face_idx_t = torch.tensor(face_param_idx, dtype=torch.long)

    AXES_T = torch.tensor(AXES, dtype=x0.dtype)
    with torch.no_grad():
        x_neut = x0.clone()
        x_neut[face_idx_t] = 0.0
        out_n = space.forward(x_neut)
        rest_n = out_n["rest_vertices"][0]
        heads_n = out_n["rest_bone_heads"][0]
        vn_g = rest_n @ AXES_T.T
        shift = torch.zeros(3, dtype=x0.dtype)
        shift[1] = -vn_g[:, 1].min()
        root_g = AXES_T @ heads_n[0]
        shift[0] = -root_g[0]
        shift[2] = -root_g[2]
        v_template = (vn_g + shift[None, :]).numpy().astype(np.float32)

    head_f = get_face_segmentation_mask(model, ["head"]).cpu().numpy()
    eye_f = get_face_segmentation_mask(model, ["eye_front.L", "eye_front.R", "eye_back.L", "eye_back.R"]).cpu().numpy()
    head_v = np.unique(faces[head_f])
    eye_v = np.unique(faces[eye_f])
    head_center = 0.5 * (v_template[head_v].min(0) + v_template[head_v].max(0))
    head_center_t = torch.tensor(head_center, dtype=x0.dtype)

    # 1. Auto-map MediaPipe landmarks -> Anny vertices on the neutral template
    mp_ids, anny_lm_v, lm_weights = _render_template_and_map_landmarks(detector, v_template, faces, head_v, eye_v)
    print(f"  mapped {len(mp_ids)} MediaPipe landmarks -> Anny face vertices")
    anny_lm_t = torch.tensor(anny_lm_v, dtype=torch.long)
    lm_w_base = torch.tensor(lm_weights, dtype=torch.float32)

    # 2. Load all 5 close-up photos, detect MediaPipe landmarks (02, 03, 04) & silhouettes (01..05)
    raw_views = discover_close_views(photos_dir)
    views: list[ViewData] = []
    obs_lms: list[np.ndarray | None] = []
    init_cams: list[CameraParams] = []

    head_pos = v_template[head_v]
    head_nrm = vertex_normals(v_template, faces)[head_v].astype(np.float32)
    head_verts_c = head_pos - head_center[None, :]
    y0_h, y1_h = float(head_verts_c[:, 1].min()), float(head_verts_c[:, 1].max())
    crown_mask = head_verts_c[:, 1] > (y1_h - 0.22 * (y1_h - y0_h))
    eye_pos = v_template[eye_v]
    eye_L_c = eye_pos[eye_pos[:, 0] > 0].mean(axis=0) - head_center
    eye_R_c = eye_pos[eye_pos[:, 0] <= 0].mean(axis=0) - head_center

    for path, yaw_deg, prio in raw_views:
        v = load_and_segment_view(path, yaw_deg, prio, work_max_dim=1024)
        cam = align_camera_to_view(v, head_verts_c, head_nrm, crown_mask, eye_L_c, eye_R_c)
        rgb_u8 = np.clip(v.rgb * 255.0, 0, 255).astype(np.uint8)
        lms = _detect_landmarks_rgb(detector, rgb_u8) if abs(yaw_deg) < 70.0 else None
        views.append(v)
        obs_lms.append(lms)
        init_cams.append(cam)
        print(
            f"  view {v.name:22s}: yaw={math.degrees(cam.yaw):+6.1f}° "
            f"landmarks={'478' if lms is not None else 'profile-only'}"
        )

    # Prepare per-view tensors (landmarks for 02/03/04, downsampled skin SDF + contour for 01/05 profiles)
    view_tensors = []
    step_h = max(1, len(head_v) // 1400)
    prof_head_idx = torch.tensor(head_v[::step_h], dtype=torch.long)
    prof_non_crown = torch.tensor(~crown_mask[::step_h], dtype=torch.bool)

    for v, lms, cam in zip(views, obs_lms, init_cams):
        vh, vw, _ = v.rgb.shape
        entry: dict = {
            "name": v.name,
            "h": vh,
            "w": vw,
            "yaw_init": cam.yaw,
            "yaw": torch.tensor(cam.yaw, dtype=torch.float32, requires_grad=True),
            "pitch": torch.tensor(cam.pitch, dtype=torch.float32, requires_grad=True),
            "roll": torch.tensor(cam.roll, dtype=torch.float32, requires_grad=True),
            "focal": torch.tensor(cam.focal, dtype=torch.float32, requires_grad=True),
            "tx": torch.tensor(cam.tx, dtype=torch.float32, requires_grad=True),
            "ty": torch.tensor(cam.ty, dtype=torch.float32, requires_grad=True),
            "tz": torch.tensor(cam.tz, dtype=torch.float32, requires_grad=True),
        }
        if lms is not None:
            entry["lms_obs"] = torch.tensor(lms[mp_ids], dtype=torch.float32)  # (L, 2)
            # On 3/4 views, down-weight far-side jawline/cheek landmarks that wrap around the silhouette
            vx = v_template[anny_lm_v, 0] - head_center[0]
            w_v = lm_w_base.clone()
            if v.yaw_init_deg < -20.0:  # right 3/4: left side (+x) is far side
                w_v = torch.where(torch.tensor(vx > 0.045), w_v * 0.25, w_v)
            elif v.yaw_init_deg > 20.0:  # left 3/4: right side (-x) is far side
                w_v = torch.where(torch.tensor(vx < -0.045), w_v * 0.25, w_v)
            entry["lms_w"] = w_v
        else:
            # Side profile (01-close_right, 05-close_left): skin contour SDF for exact Z-depth
            ds = max(1, vh // 256)
            hm_s = v.head_mask[::ds, ::ds]
            sm_s = v.skin_mask[::ds, ::ds]
            hs, ws = hm_s.shape
            entry["hs"], entry["ws"] = hs, ws
            entry["sdf_head"] = torch.from_numpy(_signed_distance_field(hm_s, max_steps=64)).float()[None, None]
            hm_t, sm_t = torch.from_numpy(hm_s), torch.from_numpy(sm_s)
            contour = (hm_t & ~_erode(hm_t, 3)) & sm_t
            cy, cx = np.nonzero(contour.numpy())
            if len(cx) > 350:
                idx = np.linspace(0, len(cx) - 1, 350, dtype=int)
                cy, cx = cy[idx], cx[idx]
            entry["contour_xy"] = torch.tensor(np.stack([cx, cy], axis=1), dtype=torch.float32)
        view_tensors.append(entry)

    # 3. Stage A: Lock cameras tightly to MediaPipe landmarks (shape fixed at neutral)
    cam_params_all = []
    for vt in view_tensors:
        cam_params_all.extend([vt["yaw"], vt["pitch"], vt["roll"], vt["tx"], vt["ty"], vt["tz"]])
    opt_cam = torch.optim.Adam(cam_params_all, lr=0.012)
    lm_pts_init = torch.tensor(v_template[anny_lm_v] - head_center[None, :], dtype=torch.float32)
    for it in range(120):
        opt_cam.zero_grad()
        loss = torch.tensor(0.0)
        for vt in view_tensors:
            if "lms_obs" not in vt:
                continue
            u, v, _ = _project_points_t(
                lm_pts_init, vt["yaw"], vt["pitch"], vt["roll"], vt["focal"],
                vt["tx"], vt["ty"], vt["tz"], vt["h"], vt["w"],
            )
            proj = torch.stack([u, v], dim=-1)
            err = torch.norm(proj - vt["lms_obs"], dim=-1) / float(vt["h"]) * 1000.0  # permille of image height
            loss = loss + (F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=2.0) * vt["lms_w"]).mean()
        loss.backward()
        opt_cam.step()

    # Measure initial landmark error (in pixels at 1024px height)
    with torch.no_grad():
        init_px_errs = []
        for vt in view_tensors:
            if "lms_obs" not in vt:
                continue
            u, v, _ = _project_points_t(
                lm_pts_init, vt["yaw"], vt["pitch"], vt["roll"], vt["focal"],
                vt["tx"], vt["ty"], vt["tz"], vt["h"], vt["w"],
            )
            e = torch.norm(torch.stack([u, v], dim=-1) - vt["lms_obs"], dim=-1)
            init_px_errs.append(float(e.mean()))
        init_lm_px = float(np.mean(init_px_errs))
    print(f"  initial neutral landmark error (02/03/04): {init_lm_px:.2f} px")

    # 4. Stage B: Joint optimization of shared facial `shape` + 5 cameras
    x_fixed = x0.clone().detach()
    x_face = torch.zeros(len(face_param_idx), dtype=x0.dtype, requires_grad=True)
    opt_joint = torch.optim.Adam([
        {"params": [x_face], "lr": 0.025},
        {"params": cam_params_all, "lr": 0.003},
    ])

    for it in range(220):
        opt_joint.zero_grad()
        x_cur = x_fixed.clone()
        x_cur[face_idx_t] = torch.clamp(x_face, -0.80, 0.80)
        out = space.forward(x_cur)
        v_cur = out["rest_vertices"][0] @ AXES_T.T + shift[None, :]
        lm_pts = (v_cur[anny_lm_t] - head_center_t[None, :]).float()
        prof_pts = (v_cur[prof_head_idx] - head_center_t[None, :]).float()

        loss_lm = torch.tensor(0.0)
        loss_prof = torch.tensor(0.0)
        n_lm_v, n_pr_v = 0, 0
        for vt in view_tensors:
            if "lms_obs" in vt:
                u, v, _ = _project_points_t(
                    lm_pts, vt["yaw"], vt["pitch"], vt["roll"], vt["focal"],
                    vt["tx"], vt["ty"], vt["tz"], vt["h"], vt["w"],
                )
                proj = torch.stack([u, v], dim=-1)
                err = torch.norm(proj - vt["lms_obs"], dim=-1) / float(vt["h"]) * 1000.0
                loss_lm = loss_lm + (F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=1.5) * vt["lms_w"]).mean()
                n_lm_v += 1
            else:
                hs, ws = vt["hs"], vt["ws"]
                u, v, _ = _project_points_t(
                    prof_pts, vt["yaw"], vt["pitch"], vt["roll"], vt["focal"],
                    vt["tx"], vt["ty"], vt["tz"], hs, ws,
                )
                gx = (u / (ws - 1.0)) * 2.0 - 1.0
                gy = (v / (hs - 1.0)) * 2.0 - 1.0
                grid = torch.stack([gx, gy], dim=-1)[None, None]
                sd_h = F.grid_sample(vt["sdf_head"], grid, align_corners=True, padding_mode="border")[0, 0, 0]
                l_in = F.relu(sd_h[prof_non_crown]).pow(2).mean()
                proj_xy = torch.stack([u[prof_non_crown], v[prof_non_crown]], dim=-1)
                min_d = torch.cdist(vt["contour_xy"], proj_xy).min(dim=1).values
                l_cnt = F.smooth_l1_loss(min_d, torch.zeros_like(min_d), beta=3.0)
                loss_prof = loss_prof + (l_in * 0.6 + l_cnt * 1.0)
                n_pr_v += 1

        loss_lm = loss_lm / max(n_lm_v, 1)
        loss_prof = loss_prof / max(n_pr_v, 1)

        # Symmetry + anatomical prior so sliders stay clean and natural
        loss_sym = torch.tensor(0.0, dtype=x0.dtype)
        for il, ir in sym_pairs:
            loss_sym = loss_sym + (x_cur[il] - x_cur[ir]).pow(2)
        loss_reg = x_face.pow(2).mean() * 0.45 + loss_sym * 2.5

        loss = loss_lm * 1.2 + loss_prof * 0.45 + loss_reg.float()
        loss.backward()
        opt_joint.step()

        with torch.no_grad():
            x_face.clamp_(-0.80, 0.80)
        if it in (130, 180):
            for g in opt_joint.param_groups:
                g["lr"] *= 0.4

    with torch.no_grad():
        x_final = x_fixed.clone()
        x_final[face_idx_t] = x_face.detach()
        out_f = space.forward(x_final)
        v_final = (out_f["rest_vertices"][0] @ AXES_T.T + shift[None, :]).numpy().astype(np.float32)
        lm_pts_f = torch.tensor(v_final[anny_lm_v] - head_center[None, :], dtype=torch.float32)
        fin_px_errs = []
        for vt in view_tensors:
            if "lms_obs" not in vt:
                continue
            u, v, _ = _project_points_t(
                lm_pts_f, vt["yaw"], vt["pitch"], vt["roll"], vt["focal"],
                vt["tx"], vt["ty"], vt["tz"], vt["h"], vt["w"],
            )
            e = torch.norm(torch.stack([u, v], dim=-1) - vt["lms_obs"], dim=-1)
            fin_px_errs.append(float(e.mean()))
        final_lm_px = float(np.mean(fin_px_errs))
    print(f"  fitted landmark error (02/03/04): {init_lm_px:.2f} px -> {final_lm_px:.2f} px ({len(face_param_idx)} facial params)")

    fitted_vals = space.values(x_final, digits=3)
    fitted_face_shape = {
        k: v for k, v in fitted_vals.get("shape", {}).items() if k.startswith(PHOTO_FIT_PREFIXES)
    }

    if write_yaml:
        _write_fitted_yaml(person.path, fitted_face_shape)

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        _save_landmark_debug(debug_dir / "fit_photos_landmarks.jpg", views, view_tensors, lm_pts_f)

    return {
        "init_lm_px": init_lm_px,
        "final_lm_px": final_lm_px,
        "fitted_face_shape": fitted_face_shape,
    }


def _write_fitted_yaml(person_path: Path, fitted_face_shape: dict[str, float]) -> None:
    data = yaml.safe_load(person_path.read_text()) or {}
    shape = dict(data.get("shape") or {})
    for k in list(shape):
        if k.startswith(PHOTO_FIT_PREFIXES):
            del shape[k]
    new_shape: dict[str, float] = {}
    for k in sorted(fitted_face_shape):
        if abs(fitted_face_shape[k]) >= 0.005:
            new_shape[k] = round(float(fitted_face_shape[k]), 3)
    for k, v in shape.items():
        new_shape[k] = v
    data["shape"] = new_shape
    # Ensure any previous scan head_delta is removed
    exp = dict(data.get("export") or {})
    exp.pop("head_delta", None)
    data["export"] = exp
    header = "# yaml-language-server: $schema=../params.schema.json\n"
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=100)
    person_path.write_text(header + body)


def _save_landmark_debug(out_path: Path, views: list[ViewData], view_tensors: list[dict], lm_pts_f: torch.Tensor) -> None:
    """Save 3-panel overlay (02, 03, 04) with green=detected MediaPipe, red=fitted Anny vertices."""
    panels = []
    target_h = 640
    for v, vt in zip(views, view_tensors):
        if "lms_obs" not in vt:
            continue
        vis = np.clip(v.rgb * 255.0, 0, 255).astype(np.uint8).copy()
        vh, vw, _ = vis.shape
        with torch.no_grad():
            u, vv, _ = _project_points_t(
                lm_pts_f, vt["yaw"], vt["pitch"], vt["roll"], vt["focal"],
                vt["tx"], vt["ty"], vt["tz"], vh, vw,
            )
        obs = vt["lms_obs"].numpy()
        prd = np.stack([u.numpy(), vv.numpy()], axis=-1)
        for x, y in obs:
            xi, yi = int(round(x)), int(round(y))
            if 3 <= xi < vw - 3 and 3 <= yi < vh - 3:
                vis[yi - 3 : yi + 4, xi - 3 : xi + 4] = [0, 235, 90]
        for x, y in prd:
            xi, yi = int(round(x)), int(round(y))
            if 2 <= xi < vw - 2 and 2 <= yi < vh - 2:
                vis[yi - 2 : yi + 3, xi - 2 : xi + 3] = [255, 45, 45]
        tw = int(round(vw * target_h / vh))
        panels.append(np.asarray(Image.fromarray(vis).resize((tw, target_h), Image.Resampling.LANCZOS)))
    if panels:
        Image.fromarray(np.concatenate(panels, axis=1)).save(out_path, format="JPEG", quality=90)
