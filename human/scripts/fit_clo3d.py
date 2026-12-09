"""Extract and fit the CLO3D T-shirt and Jeans from `assets/clothes/t-shirt-jeans/Tshirt and Jeans.obj`
onto Harishankar's Anny/MakeHuman body, then export clean `.obj` + `.mhclo` + `1024x1024` textures
into `assets/clothes/tshirt/` and `assets/clothes/jeans/`.

Pipeline:
  1. Parse `Tshirt and Jeans.obj` -> source CLO3D avatar (`g body`), T-shirt panels (`Body_FRONT_*`,
     `rib_FRONT_*`, UDIM 1011), and Jeans panels (`Denim_Lightweight_*`, UDIM 1001).
  2. Pose Harishankar into the exact CLO3D standing pose (arms down ~36 deg, legs ~4.5 deg inward).
  3. Build per-part cylindrical cross-section correspondences (torso, L/R arms, L/R legs) between
     the CLO3D avatar and Harishankar standing, and fit a smooth 3D Multiquadric RBF warp.
  4. Warp the CLO3D T-shirt and Jeans smoothly onto Harishankar standing (preserving all real
     CLO3D cloth folds, ribbed collar, hems, and seams with zero body impressions), enforce gentle
     body clearance, transfer smoothed Mixamo bone weights, and inverse-LBS into rest A-pose.
  5. Export `.obj` + `.mhclo` bound to MakeHuman `hm08` vertices so `humangen build` runs in ~1-2 s.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent  # human/
sys.path.insert(0, str(HERE))

from humangen.build import build
from humangen.config import load
from humangen.gltf import skin
from humangen.model import load_model

SRC_DIR = HERE / "assets" / "clothes" / "t-shirt-jeans"
DST_TSHIRT = HERE / "assets" / "clothes" / "tshirt"
DST_JEANS = HERE / "assets" / "clothes" / "jeans"


def parse_clo3d(obj_path: Path):
    """Extract body, tshirt, and jeans meshes (in metres) from the CLO3D OBJ."""
    vs = []
    vts = []
    faces_by = {"body": [], "tshirt": [], "jeans": []}
    fvt_by = {"tshirt": [], "jeans": []}
    sleeve_faces = []
    cur_g = cur_m = ""

    with obj_path.open("r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                vts.append((float(p[1]), float(p[2])))
            elif line.startswith("g ") or line.startswith("o "):
                cur_g = line.strip()
            elif line.startswith("usemtl"):
                p = line.strip().split(None, 1)
                cur_m = p[1] if len(p) > 1 else ""
            elif line.startswith("f "):
                key = None
                if cur_g == "g body":
                    key = "body"
                elif cur_m in ("Body_FRONT_1394555", "rib_FRONT_1394562"):
                    key = "tshirt"
                elif cur_m == "Denim_Lightweight_FRONT_1394546":
                    key = "jeans"
                if key is None:
                    continue
                is_slv = cur_g in ("g Sleeves", "g Sleeves_1")
                toks = line.split()[1:]
                v_ids, vt_ids = [], []
                for tok in toks:
                    sp = tok.split("/")
                    v_ids.append(int(sp[0]) - 1)
                    vt_ids.append(int(sp[1]) - 1 if len(sp) > 1 and sp[1] else 0)
                for i in range(1, len(v_ids) - 1):
                    faces_by[key].append((v_ids[0], v_ids[i], v_ids[i + 1]))
                    if key in fvt_by:
                        fvt_by[key].append((vt_ids[0], vt_ids[i], vt_ids[i + 1]))
                    if key == "tshirt":
                        sleeve_faces.append(is_slv)

    vs_arr = np.asarray(vs, dtype=np.float64) * 0.01  # cm -> m
    vts_arr = np.asarray(vts, dtype=np.float64)

    def compact(key: str, uv_shift=(0.0, 0.0)):
        f = np.asarray(faces_by[key], dtype=np.int64)
        uniq_v, inv_v = np.unique(f.ravel(), return_inverse=True)
        v_sub = vs_arr[uniq_v]
        f_sub = inv_v.reshape(-1, 3)
        if key not in fvt_by:
            return v_sub, f_sub, None, None
        ft = np.asarray(fvt_by[key], dtype=np.int64)
        uniq_vt, inv_vt = np.unique(ft.ravel(), return_inverse=True)
        vt_sub = vts_arr[uniq_vt].copy()
        vt_sub[:, 0] -= uv_shift[0]
        vt_sub[:, 1] -= uv_shift[1]
        ft_sub = inv_vt.reshape(-1, 3)
        return v_sub, f_sub, vt_sub, ft_sub

    body_v, body_f, _, _ = compact("body")
    ts_v, ts_f, ts_vt, ts_ft = compact("tshirt", uv_shift=(0.0, 1.0))  # UDIM 1011
    ts_v, ts_f, ts_vt, ts_ft, ts_is_sleeve = _keep_outer_tshirt_shells(
        ts_v, ts_f, ts_vt, ts_ft, np.asarray(sleeve_faces, dtype=bool)
    )
    jn_v, jn_f, jn_vt, jn_ft = compact("jeans", uv_shift=(0.0, 0.0))  # UDIM 1001
    return (body_v, body_f), (ts_v, ts_f, ts_vt, ts_ft, ts_is_sleeve), (jn_v, jn_f, jn_vt, jn_ft)


def _keep_outer_tshirt_shells(v: np.ndarray, f: np.ndarray, vt: np.ndarray, ft: np.ndarray, is_sleeve_f: np.ndarray):
    """CLO3D exports thick 2-layer T-shirt panels (exact twin outer + inner shells ~1 mm apart).
    Keep ONLY the outer shell of each twin pair (eliminating 100% of overlapping inner/outer triangles)."""
    n_v = len(v)
    adj: list[list[int]] = [[] for _ in range(n_v)]
    for a, b, c in f:
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
    comp = np.full(n_v, -1, dtype=np.int32)
    comps: list[np.ndarray] = []
    for i in range(n_v):
        if comp[i] >= 0:
            continue
        st = [i]
        comp[i] = len(comps)
        verts = []
        while st:
            u = st.pop()
            verts.append(u)
            for nb in adj[u]:
                if comp[nb] < 0:
                    comp[nb] = comp[i]
                    st.append(nb)
        comps.append(np.asarray(verts, dtype=np.int64))

    # Compute outward score for each component: mean dot(face_normal, radial_from_center)
    center = v.mean(axis=0)
    f_comp = comp[f[:, 0]]
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fc = (p0 + p1 + p2) / 3.0
    rad = fc - center[None, :]
    rad[:, 1] = 0.0
    f_out = np.sum(fn * rad, axis=1)

    # Group twin shells by identical vertex count & similar centroid (within 2 cm)
    keep_cids: set[int] = set()
    used: set[int] = set()
    for ci, cv in enumerate(comps):
        if ci in used or len(cv) < 150:
            # Skip tiny CLO3D side-wall thickness strips (<150 verts)
            continue
        c_mean = v[cv].mean(axis=0)
        # Look for a twin shell with same vertex count (within +-5) and close centroid
        twin = None
        for cj in range(ci + 1, len(comps)):
            if cj in used:
                continue
            if abs(len(comps[cj]) - len(cv)) <= 5 and np.linalg.norm(v[comps[cj]].mean(axis=0) - c_mean) < 0.025:
                twin = cj
                break
        if twin is not None:
            used.add(ci)
            used.add(twin)
            s_i = float(f_out[f_comp == ci].sum())
            s_j = float(f_out[f_comp == twin].sum())
            keep_cids.add(ci if s_i >= s_j else twin)
        else:
            used.add(ci)
            if float(f_out[f_comp == ci].sum()) > 0:
                keep_cids.add(ci)

    keep_f = np.isin(f_comp, list(keep_cids))
    f_k = f[keep_f]
    ft_k = ft[keep_f]
    slv_k = is_sleeve_f[keep_f]

    uniq_v, inv_v = np.unique(f_k.ravel(), return_inverse=True)
    v_out = v[uniq_v]
    f_out_arr = inv_v.reshape(-1, 3)

    uniq_vt, inv_vt = np.unique(ft_k.ravel(), return_inverse=True)
    vt_out = vt[uniq_vt]
    ft_out_arr = inv_vt.reshape(-1, 3)

    ts_is_sleeve = np.zeros(len(v_out), dtype=bool)
    if slv_k.any():
        ts_is_sleeve[np.unique(f_out_arr[slv_k])] = True
    return v_out, f_out_arr, vt_out, ft_out_arr, ts_is_sleeve


def _cyl_ring_samples(pts: np.ndarray, y_vals: np.ndarray, cx_fn, cz_fn, n_theta: int = 16, dy: float = 0.022):
    """Sample radial surface envelope (r(theta)) at given heights around a centerline (cx(y), cz(y))."""
    thetas = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
    half_dth = np.pi / n_theta * 1.15
    out_pts = []
    out_valid = []
    for y in y_vals:
        cx, cz = cx_fn(y), cz_fn(y)
        band = pts[np.abs(pts[:, 1] - y) < dy]
        if len(band) < 8:
            out_pts.append(np.zeros((n_theta, 3)))
            out_valid.append(np.zeros(n_theta, dtype=bool))
            continue
        dx = band[:, 0] - cx
        dz = band[:, 2] - cz
        ang = np.arctan2(dz, dx)
        rad = np.sqrt(dx * dx + dz * dz)
        ring = np.zeros((n_theta, 3))
        valid = np.zeros(n_theta, dtype=bool)
        for k, th in enumerate(thetas):
            da = np.abs(np.arctan2(np.sin(ang - th), np.cos(ang - th)))
            sel = da < half_dth
            if sel.any():
                r_q = float(np.percentile(rad[sel], 85))
                ring[k] = [cx + r_q * np.cos(th), y, cz + r_q * np.sin(th)]
                valid[k] = True
        out_pts.append(ring)
        out_valid.append(valid)
    return np.asarray(out_pts), np.asarray(out_valid)


def build_correspondences(clo_v: np.ndarray, hari_v: np.ndarray, lm: dict[str, np.ndarray]):
    """Build per-part cylindrical surface correspondences (src_clo -> dst_hari) for torso, arms, and legs."""
    src_list, dst_list = [], []

    # Normalized height anchors
    h_neck = float(lm["neck"][1])
    h_shoulder = float(lm["l_arm"][1])
    h_hips = float(lm["hips"][1])
    h_crotch = h_hips - 0.145
    h_ankle = float(lm["l_foot"][1])

    # 1. Torso: crotch+0.03 to neck-0.01, strictly inside the armpits (|x| < 0.165)
    ys_torso = np.linspace(h_crotch + 0.03, h_neck - 0.01, 14)
    clo_torso = clo_v[np.abs(clo_v[:, 0]) < 0.165]
    hari_torso = hari_v[np.abs(hari_v[:, 0]) < 0.205]

    def torso_center(pts):
        def cx(y):
            b = pts[np.abs(pts[:, 1] - y) < 0.025]
            return float(b[:, 0].mean()) if len(b) else 0.0

        def cz(y):
            b = pts[np.abs(pts[:, 1] - y) < 0.025]
            return float(b[:, 2].mean()) if len(b) else 0.0

        return cx, cz

    c_pts, c_ok = _cyl_ring_samples(clo_torso, ys_torso, *torso_center(clo_torso), n_theta=16)
    h_pts, h_ok = _cyl_ring_samples(hari_torso, ys_torso, *torso_center(hari_torso), n_theta=16)
    both = c_ok & h_ok
    src_list.append(c_pts[both])
    dst_list.append(h_pts[both])

    # 2. Left & Right Upper Arms: shoulder-0.03 down to elbow+0.02, strictly outside torso
    h_elbow = float(lm["l_forearm"][1])
    ys_arm = np.linspace(h_elbow + 0.02, h_shoulder - 0.03, 7)
    for side in (+1.0, -1.0):
        clo_arm = clo_v[(side * clo_v[:, 0] > 0.175) & (clo_v[:, 1] > h_elbow - 0.05) & (clo_v[:, 1] < h_shoulder + 0.05)]
        hari_arm = hari_v[(side * hari_v[:, 0] > 0.195) & (hari_v[:, 1] > h_elbow - 0.05) & (hari_v[:, 1] < h_shoulder + 0.05)]

        def arm_center(pts):
            def cx(y):
                b = pts[np.abs(pts[:, 1] - y) < 0.025]
                return float(b[:, 0].mean()) if len(b) else side * 0.22

            def cz(y):
                b = pts[np.abs(pts[:, 1] - y) < 0.025]
                return float(b[:, 2].mean()) if len(b) else 0.0

            return cx, cz

        ca_pts, ca_ok = _cyl_ring_samples(clo_arm, ys_arm, *arm_center(clo_arm), n_theta=10)
        ha_pts, ha_ok = _cyl_ring_samples(hari_arm, ys_arm, *arm_center(hari_arm), n_theta=10)
        both = ca_ok & ha_ok
        src_list.append(ca_pts[both])
        dst_list.append(ha_pts[both])

    # 3. Left & Right Legs: ankle to crotch-0.02
    ys_leg = np.linspace(h_ankle, h_crotch - 0.02, 12)
    for side in (+1.0, -1.0):
        clo_leg = clo_v[(side * clo_v[:, 0] > 0.015) & (clo_v[:, 1] < h_crotch + 0.02)]
        hari_leg = hari_v[(side * hari_v[:, 0] > 0.015) & (hari_v[:, 1] < h_crotch + 0.02)]

        def leg_center(pts):
            def cx(y):
                b = pts[np.abs(pts[:, 1] - y) < 0.025]
                return float(b[:, 0].mean()) if len(b) else side * 0.10

            def cz(y):
                b = pts[np.abs(pts[:, 1] - y) < 0.025]
                return float(b[:, 2].mean()) if len(b) else 0.0

            return cx, cz

        cl_pts, cl_ok = _cyl_ring_samples(clo_leg, ys_leg, *leg_center(clo_leg), n_theta=12)
        hl_pts, hl_ok = _cyl_ring_samples(hari_leg, ys_leg, *leg_center(hari_leg), n_theta=12)
        both = cl_ok & hl_ok
        src_list.append(cl_pts[both])
        dst_list.append(hl_pts[both])

    src_all, dst_all = np.vstack(src_list), np.vstack(dst_list)
    # Filter any outlier correspondences (> 12 cm jump)
    disp = np.linalg.norm(dst_all - src_all, axis=1)
    keep = disp < 0.12
    return src_all[keep], dst_all[keep]


def fit_rbf(src: np.ndarray, dst: np.ndarray, sigma: float = 0.11, reg: float = 0.25):
    """Fit a strictly positive-definite Gaussian RBF displacement field: f(x) = x + sum w_i exp(-||x-s_i||^2 / 2 sigma^2)."""
    n = len(src)
    d2 = (
        np.sum(src * src, axis=1, keepdims=True)
        + np.sum(src * src, axis=1)[None, :]
        - 2.0 * (src @ src.T)
    )
    K = np.exp(-np.maximum(d2, 0.0) / (2.0 * sigma * sigma)) + reg * np.eye(n)
    W = np.linalg.solve(K, dst - src)
    return W, src, sigma


def apply_rbf(pts: np.ndarray, rbf) -> np.ndarray:
    W, src, sigma = rbf
    out = np.empty_like(pts)
    chunk = 1024
    s2 = np.sum(src * src, axis=1)[None, :]
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    for i in range(0, len(pts), chunk):
        g = pts[i : i + chunk]
        d2 = np.sum(g * g, axis=1, keepdims=True) + s2 - 2.0 * (g @ src.T)
        phi = np.exp(-np.maximum(d2, 0.0) * inv2s2)
        out[i : i + chunk] = g + phi @ W
    return out


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def smooth_clearance(garment_v: np.ndarray, garment_f: np.ndarray, body_v: np.ndarray, body_n: np.ndarray, min_clear: float = 0.005):
    """Push any penetrating garment vertices cleanly outside body_v, then diffuse the push smoothly."""
    push = np.zeros_like(garment_v)
    chunk = 512
    b2 = np.sum(body_v * body_v, axis=1)[None, :]
    for i in range(0, len(garment_v), chunk):
        g = garment_v[i : i + chunk]
        d2 = np.sum(g * g, axis=1, keepdims=True) + b2 - 2.0 * (g @ body_v.T)
        nn = np.argmin(d2, axis=1)
        bv = body_v[nn]
        bn = body_n[nn]
        signed = np.sum((g - bv) * bn, axis=1)
        need = np.maximum(0.0, min_clear - signed)
        # Push any penetrating vertex within 8 cm of body cleanly outside
        near = np.sum((g - bv) ** 2, axis=1) < (0.080 ** 2)
        push[i : i + chunk] = np.where(near[:, None], bn * need[:, None], 0.0)

    # Smooth the push field over WELDED garment edges (so both sides of every panel seam move identically!)
    q_pts = np.round(garment_v * 300.0).astype(np.int64)  # ~3.3 mm weld across panel seams
    _, inv_q = np.unique(q_pts, axis=0, return_inverse=True)
    n_q = int(inv_q.max()) + 1
    wf = inv_q[garment_f]
    p_q = np.zeros((n_q, 3), dtype=np.float64)
    cnt_q = np.bincount(inv_q, minlength=n_q).astype(np.float64)
    np.add.at(p_q, inv_q, push)
    p_q /= np.maximum(cnt_q[:, None], 1.0)

    e0 = np.concatenate([wf[:, 0], wf[:, 1], wf[:, 2], wf[:, 1], wf[:, 2], wf[:, 0]])
    e1 = np.concatenate([wf[:, 1], wf[:, 2], wf[:, 0], wf[:, 0], wf[:, 1], wf[:, 2]])
    deg = np.maximum(np.bincount(e0, minlength=n_q).astype(np.float64), 1.0)
    for _ in range(6):
        acc = np.zeros_like(p_q)
        np.add.at(acc, e0, p_q[e1])
        p_q = 0.5 * p_q + 0.5 * (acc / deg[:, None])
    out = garment_v + p_q[inv_q]
    return out


def transfer_and_unpose(
    garment_v: np.ndarray,
    garment_f: np.ndarray,
    body_standing_v: np.ndarray,
    body_w_dense: np.ndarray,
    bone_mats: np.ndarray,  # (J, 4, 4) = world_standing @ inverse_bind
    bones: list[str],
    is_tshirt: bool = False,
    is_sleeve: np.ndarray | None = None,
) -> np.ndarray:
    """Transfer bone weights from body_standing_v (panel-aware so torso never grabs arm weights!) and inverse-LBS into rest A-pose."""
    n_v = len(garment_v)
    w_g = np.zeros((n_v, body_w_dense.shape[1]), dtype=np.float64)

    arm_idx = [i for i, b in enumerate(bones) if any(t in b.lower() for t in ("arm", "hand", "finger"))]
    leg_idx = [i for i, b in enumerate(bones) if any(t in b.lower() for t in ("upleg", "leg", "foot", "toe"))]
    torso_body = np.nonzero(body_w_dense[:, arm_idx].sum(axis=1) < 0.08)[0]
    leg_body = np.nonzero(body_w_dense[:, arm_idx].sum(axis=1) < 0.05)[0]

    def assign_from(vert_indices: np.ndarray, body_pool: np.ndarray):
        bv = body_standing_v[body_pool]
        bw = body_w_dense[body_pool]
        b2 = np.sum(bv * bv, axis=1)[None, :]
        chunk = 512
        for start in range(0, len(vert_indices), chunk):
            sub = vert_indices[start : start + chunk]
            g = garment_v[sub]
            d2 = np.sum(g * g, axis=1, keepdims=True) + b2 - 2.0 * (g @ bv.T)
            nn = np.argmin(d2, axis=1)
            w_g[sub] = bw[nn]

    l_arm_only = [i for i, b in enumerate(bones) if "leftarm" in b.lower() or "leftforearm" in b.lower()]
    r_arm_only = [i for i, b in enumerate(bones) if "rightarm" in b.lower() or "rightforearm" in b.lower()]
    l_arm_body = np.nonzero(body_w_dense[:, l_arm_only].sum(axis=1) > 0.45)[0]
    r_arm_body = np.nonzero(body_w_dense[:, r_arm_only].sum(axis=1) > 0.45)[0]

    if is_tshirt and is_sleeve is not None:
        # Torso panels NEVER grab arm weights -> zero armpit wings!
        assign_from(np.nonzero(~is_sleeve)[0], torso_body)
        # Sleeve panels strictly grab their respective upper-arm weights -> sleeves track arms cleanly in A-pose & T-pose!
        assign_from(np.nonzero(is_sleeve & (garment_v[:, 0] >= 0))[0], l_arm_body)
        assign_from(np.nonzero(is_sleeve & (garment_v[:, 0] < 0))[0], r_arm_body)
    elif not is_tshirt:
        # Jeans NEVER grab lowered hand/forearm weights
        assign_from(np.arange(n_v), leg_body)
    else:
        assign_from(np.arange(n_v), np.arange(len(body_standing_v)))

    if is_tshirt:
        hips_idx = bones.index("mixamorig:Hips")
        leg_sum = w_g[:, leg_idx].sum(axis=1)
        w_g[:, leg_idx] *= 0.05
        w_g[:, hips_idx] += leg_sum * 0.95

    # Smooth weights across welded garment topology so armhole seam blends smoothly
    q_pts = np.round(garment_v * 500.0).astype(np.int64)  # 2 mm weld for seam continuity
    _, inv_q = np.unique(q_pts, axis=0, return_inverse=True)
    wf = inv_q[garment_f]
    n_q = int(inv_q.max()) + 1
    w_q = np.zeros((n_q, w_g.shape[1]), dtype=np.float64)
    cnt_q = np.bincount(inv_q, minlength=n_q).astype(np.float64)
    np.add.at(w_q, inv_q, w_g)
    w_q /= np.maximum(cnt_q[:, None], 1.0)

    e0 = np.concatenate([wf[:, 0], wf[:, 1], wf[:, 2], wf[:, 1], wf[:, 2], wf[:, 0]])
    e1 = np.concatenate([wf[:, 1], wf[:, 2], wf[:, 0], wf[:, 0], wf[:, 1], wf[:, 2]])
    deg = np.maximum(np.bincount(e0, minlength=n_q).astype(np.float64), 1.0)
    for _ in range(5):
        acc = np.zeros_like(w_q)
        np.add.at(acc, e0, w_q[e1])
        w_q = 0.65 * w_q + 0.35 * (acc / deg[:, None])
    w_q /= np.maximum(w_q.sum(axis=1, keepdims=True), 1e-12)
    w_g = w_q[inv_q]

    # Inverse LBS: M_v = sum_j w_g[v, j] * bone_mats[j], then v_rest = M_v^{-1} @ [v_standing, 1]
    M = np.tensordot(w_g, bone_mats, axes=([1], [0]))  # (n_v, 4, 4)
    vh = np.concatenate([garment_v, np.ones((n_v, 1))], axis=1)
    v_rest = np.linalg.solve(M, vh[..., None])[..., 0][:, :3]
    return v_rest


def write_obj(path: Path, v: np.ndarray, vt: np.ndarray, f: np.ndarray, ft: np.ndarray):
    lines = ["# Extracted & fitted from CLO3D Tshirt and Jeans.obj\n"]
    # Write positions in MakeHuman decimetres for standard .obj convention
    for p in v * 10.0:
        lines.append(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
    for t in vt:
        lines.append(f"vt {t[0]:.5f} {t[1]:.5f}\n")
    for fv, fvt in zip(f + 1, ft + 1):
        lines.append(f"f {fv[0]}/{fvt[0]} {fv[1]}/{fvt[1]} {fv[2]}/{fvt[2]}\n")
    path.write_text("".join(lines))


def write_mhclo(
    path: Path,
    name: str,
    obj_name: str,
    garment_rest_v: np.ndarray,
    body_rest_v: np.ndarray,
    body_faces: np.ndarray,
    base_mesh_indices: np.ndarray,
    body_w_dense: np.ndarray | None = None,
    bones: list[str] | None = None,
    is_sleeve: np.ndarray | None = None,
    is_pants: bool = False,
):
    """Bind each garment rest vertex to its nearest valid body triangle in hm08 indices and write a .mhclo.

    When `is_sleeve` / `is_pants` are provided with `body_w_dense`, bindings are strictly
    panel-aware (sleeve vertices bind ONLY to arm/shoulder triangles; torso vertices bind ONLY
    to torso/spine/neck triangles; pants vertices bind ONLY to pelvis/leg triangles), guaranteeing
    clean rigging in T-pose, raised-arm, and walking poses.
    """
    mh_to_anny = {int(mh_i): int(a_i) for a_i, mh_i in enumerate(base_mesh_indices)}
    scale_defs = [
        ("x_scale", 5399, 11998, 0),
        ("y_scale", 791, 881, 1),
        ("z_scale", 962, 5320, 2),
    ]
    lines = [
        "# Generated and panel-bound to hm08 / Anny\n",
        "basemesh hm08\n",
        f"name {name}\n",
        f"obj_file {obj_name}\n",
    ]
    for label, m1, m2, ax in scale_defs:
        a1, a2 = mh_to_anny[m1], mh_to_anny[m2]
        dist_dm = abs(float(body_rest_v[a1, ax] - body_rest_v[a2, ax])) * 10.0
        lines.append(f"{label} {m1} {m2} {dist_dm:.4f}\n")
    lines.append("verts 0\n")

    tri_centers = body_rest_v[body_faces].mean(axis=1)  # (F, 3)

    # Build per-panel allowed body-face index pools
    all_f = np.arange(len(body_faces))
    torso_f = all_f
    l_arm_f = all_f
    r_arm_f = all_f
    leg_f = all_f
    if body_w_dense is not None and bones is not None:
        face_w = body_w_dense[body_faces].mean(axis=1)  # (F, J)
        l_arm_idx = [i for i, b in enumerate(bones) if "leftarm" in b.lower() or "leftforearm" in b.lower() or "leftshoulder" in b.lower()]
        r_arm_idx = [i for i, b in enumerate(bones) if "rightarm" in b.lower() or "rightforearm" in b.lower() or "rightshoulder" in b.lower()]
        any_arm_idx = [i for i, b in enumerate(bones) if any(t in b.lower() for t in ("arm", "hand", "finger"))]
        leg_idx = [i for i, b in enumerate(bones) if any(t in b.lower() for t in ("upleg", "leg", "foot", "toe"))]

        arm_sum = face_w[:, any_arm_idx].sum(axis=1)
        leg_sum = face_w[:, leg_idx].sum(axis=1)
        l_arm_only = [i for i, b in enumerate(bones) if "leftarm" in b.lower() or "leftforearm" in b.lower()]
        r_arm_only = [i for i, b in enumerate(bones) if "rightarm" in b.lower() or "rightforearm" in b.lower()]

        # Torso triangles: no arm weights and no leg weights (keeps untucked T-shirt hem anchored to Hips/Spine!)
        torso_f = np.nonzero((arm_sum < 0.05) & (leg_sum < 0.15))[0]
        # Left/Right sleeve triangles: strictly on the respective upper arm (never ribs/torso!)
        l_arm_f = np.nonzero(face_w[:, l_arm_only].sum(axis=1) > 0.45)[0]
        r_arm_f = np.nonzero(face_w[:, r_arm_only].sum(axis=1) > 0.45)[0]
        # Leg/pelvis triangles: never hands/arms
        leg_f = np.nonzero(arm_sum < 0.05)[0]

    best_f_all = np.zeros(len(garment_rest_v), dtype=np.int64)

    def bind_subset(vert_ids: np.ndarray, face_pool: np.ndarray):
        if len(vert_ids) == 0:
            return
        tc = tri_centers[face_pool]
        tc2 = np.sum(tc * tc, axis=1)[None, :]
        chunk = 512
        for start in range(0, len(vert_ids), chunk):
            sub = vert_ids[start : start + chunk]
            g = garment_rest_v[sub]
            d2 = np.sum(g * g, axis=1, keepdims=True) + tc2 - 2.0 * (g @ tc.T)
            best_f_all[sub] = face_pool[np.argmin(d2, axis=1)]

    if is_sleeve is not None:
        bind_subset(np.nonzero(~is_sleeve)[0], torso_f)
        bind_subset(np.nonzero(is_sleeve & (garment_rest_v[:, 0] >= 0))[0], l_arm_f)
        bind_subset(np.nonzero(is_sleeve & (garment_rest_v[:, 0] < 0))[0], r_arm_f)
    elif is_pants:
        bind_subset(np.arange(len(garment_rest_v)), leg_f)
    else:
        bind_subset(np.arange(len(garment_rest_v)), all_f)

    for j, fi in enumerate(best_f_all):
        i0, i1, i2 = body_faces[fi]
        p0, p1, p2 = body_rest_v[i0], body_rest_v[i1], body_rest_v[i2]
        v0, v1, v2 = p1 - p0, p2 - p0, garment_rest_v[j] - p0
        d00 = float(np.dot(v0, v0))
        d01 = float(np.dot(v0, v1))
        d11 = float(np.dot(v1, v1))
        d20 = float(np.dot(v2, v0))
        d21 = float(np.dot(v2, v1))
        denom = d00 * d11 - d01 * d01
        if abs(denom) > 1e-12:
            bw1 = (d11 * d20 - d01 * d21) / denom
            bw2 = (d00 * d21 - d01 * d20) / denom
            bw0 = 1.0 - bw1 - bw2
            bw0, bw1, bw2 = max(0.0, bw0), max(0.0, bw1), max(0.0, bw2)
            s = bw0 + bw1 + bw2
            bw0, bw1, bw2 = bw0 / s, bw1 / s, bw2 / s
        else:
            bw0, bw1, bw2 = 1.0 / 3, 1.0 / 3, 1.0 / 3
        base_pt = bw0 * p0 + bw1 * p1 + bw2 * p2
        off_dm = (garment_rest_v[j] - base_pt) * 10.0  # metres -> MakeHuman decimetres
        m0, m1, m2 = int(base_mesh_indices[i0]), int(base_mesh_indices[i1]), int(base_mesh_indices[i2])
        lines.append(
            f" {m0:5d} {m1:5d} {m2:5d} {bw0:.5f} {bw1:.5f} {bw2:.5f} "
            f"{off_dm[0]:.5f} {off_dm[1]:.5f} {off_dm[2]:.5f}\n"
        )

    path.write_text("".join(lines))


def main():
    print("1. Parsing CLO3D Tshirt and Jeans.obj...")
    (clo_body_v, clo_body_f), (ts_v, ts_f, ts_vt, ts_ft, ts_is_sleeve), (jn_v, jn_f, jn_vt, jn_ft) = parse_clo3d(
        SRC_DIR / "Tshirt and Jeans.obj"
    )
    print(f"   CLO body: {len(clo_body_v)} v | tshirt: {len(ts_v)} v ({int(ts_is_sleeve.sum())} sleeve), {len(ts_f)} f | jeans: {len(jn_v)} v, {len(jn_f)} f")

    print("2. Building Harishankar standing pose...")
    p = load(HERE / "people" / "harishankar.yaml")
    p.outfit.tshirt = None
    p.outfit.pants = None
    p_stand = copy.deepcopy(p)
    p_stand.values = copy.deepcopy(p.values)
    p_stand.values["pose"] = {
        "mixamorig:LeftArm": [0, 36, 0],
        "mixamorig:RightArm": [0, -36, 0],
        "mixamorig:LeftUpLeg": [0, 4.5, 0],
        "mixamorig:RightUpLeg": [0, -4.5, 0],
    }
    r_stand = build(p_stand)
    model = load_model("mixamo")
    base_idx = model.base_mesh_vertex_indices.cpu().numpy()
    body_faces = model.faces.cpu().numpy()

    # Unsplit body rest & standing vertices (13,718)
    # Build inverse map from Anny vertex index -> first glTF vertex index
    first_gltf = np.zeros(len(base_idx), dtype=np.int64)
    first_gltf[r_stand.vertex_source] = np.arange(len(r_stand.vertex_source))
    hari_rest_v = r_stand.positions[first_gltf]
    hari_stand_v = skin(r_stand)[first_gltf]
    hari_stand_n = vertex_normals(hari_stand_v, body_faces)

    # Dense bone weights for Anny vertices
    w_all = model.vertex_bone_weights.cpu().numpy()
    i_all = model.vertex_bone_indices.cpu().numpy()
    w_dense = np.zeros((len(base_idx), len(r_stand.bones)), dtype=np.float64)
    np.put_along_axis(w_dense, i_all, w_all, axis=1)
    bone_mats = r_stand.world @ r_stand.inverse_bind

    bidx = {b: i for i, b in enumerate(r_stand.bones)}
    lm = {
        "neck": r_stand.world[bidx["mixamorig:Neck"], :3, 3],
        "hips": r_stand.world[bidx["mixamorig:Hips"], :3, 3],
        "l_arm": r_stand.world[bidx["mixamorig:LeftArm"], :3, 3],
        "l_forearm": r_stand.world[bidx["mixamorig:LeftForeArm"], :3, 3],
        "l_foot": r_stand.world[bidx["mixamorig:LeftFoot"], :3, 3],
    }

    # Global height/root alignment of CLO3D -> Harishankar
    clo_y0, clo_y1 = clo_body_v[:, 1].min(), clo_body_v[:, 1].max()
    hari_y0, hari_y1 = hari_stand_v[:, 1].min(), hari_stand_v[:, 1].max()
    s_global = (hari_y1 - hari_y0) / (clo_y1 - clo_y0)
    clo_cx = float(clo_body_v[:, 0].mean())
    clo_cz = float(clo_body_v[:, 2].mean())
    hari_cx = float(hari_stand_v[:, 0].mean())
    hari_cz = float(hari_stand_v[:, 2].mean())

    def xform(pts):
        q = pts.copy()
        q[:, 0] = (q[:, 0] - clo_cx) * s_global + hari_cx
        q[:, 1] = (q[:, 1] - clo_y0) * s_global + hari_y0
        q[:, 2] = (q[:, 2] - clo_cz) * s_global + hari_cz
        return q

    clo_body_al = xform(clo_body_v)
    ts_al = xform(ts_v)
    jn_al = xform(jn_v)

    print("3. Fitting smooth 3D RBF warp (CLO3D avatar -> Harishankar standing)...")
    src_c, dst_c = build_correspondences(clo_body_al, hari_stand_v, lm)
    print(f"   Correspondences: {len(src_c)} pairs, max raw disp={np.linalg.norm(dst_c - src_c, axis=1).max()*100:.1f} cm")
    rbf = fit_rbf(src_c, dst_c, sigma=0.11, reg=0.25)

    ts_stand = apply_rbf(ts_al, rbf)
    jn_stand = apply_rbf(jn_al, rbf)
    print(f"   Warped tshirt disp max={np.linalg.norm(ts_stand - ts_al, axis=1).max()*100:.1f} cm, jeans disp max={np.linalg.norm(jn_stand - jn_al, axis=1).max()*100:.1f} cm")

    # Smooth body clearance ONLY against the single-layer body skin (NEVER against double-sided jeans!)
    jn_stand = smooth_clearance(jn_stand, jn_f, hari_stand_v, hari_stand_n, min_clear=0.010)
    ts_stand = smooth_clearance(ts_stand, ts_f, hari_stand_v, hari_stand_n, min_clear=0.012)

    # Pull covered top of jeans waistband gently inward where tucked under the untucked T-shirt hem,
    # and give the untucked T-shirt hem clean outward radial drape so denim NEVER pokes through!
    hips_y = float(lm["hips"][1])
    neck_y = float(lm["neck"][1])
    ts_hem_y = float(np.percentile(ts_stand[:, 1], 2))
    jn_under = np.clip((jn_stand[:, 1] - (ts_hem_y - 0.05)) / 0.07, 0.0, 1.0)
    jn_rad = jn_stand - np.array([hari_cx, 0.0, hari_cz])[None, :]
    jn_rad[:, 1] = 0.0
    jn_rad /= np.maximum(np.linalg.norm(jn_rad, axis=1, keepdims=True), 1e-6)
    jn_stand = jn_stand - jn_rad * (0.018 * jn_under)[:, None]

    hem_zone = np.clip((hips_y + 0.16 - ts_stand[:, 1]) / 0.18, 0.0, 1.0) * (~ts_is_sleeve).astype(np.float64)
    collar_zone = np.clip((ts_stand[:, 1] - (neck_y - 0.10)) / 0.06, 0.0, 1.0) * np.clip(1.0 - np.abs(ts_stand[:, 0]) / 0.13, 0.0, 1.0)
    ts_rad = ts_stand - np.array([hari_cx, 0.0, hari_cz])[None, :]
    ts_rad[:, 1] = 0.0
    ts_rad /= np.maximum(np.linalg.norm(ts_rad, axis=1, keepdims=True), 1e-6)
    ts_stand = ts_stand + ts_rad * (0.018 * hem_zone + 0.005 * collar_zone)[:, None]

    print("4. Inverse-LBS into rest A-pose...")
    ts_rest = transfer_and_unpose(
        ts_stand, ts_f, hari_stand_v, w_dense, bone_mats, r_stand.bones, is_tshirt=True, is_sleeve=ts_is_sleeve
    )
    jn_rest = transfer_and_unpose(jn_stand, jn_f, hari_stand_v, w_dense, bone_mats, r_stand.bones, is_tshirt=False)

    print("5. Writing clean .obj, .mhclo, and 1024x1024 textures...")
    DST_TSHIRT.mkdir(parents=True, exist_ok=True)
    DST_JEANS.mkdir(parents=True, exist_ok=True)

    write_obj(DST_TSHIRT / "tshirt.obj", ts_rest, ts_vt, ts_f, ts_ft)
    write_mhclo(DST_TSHIRT / "tshirt.mhclo", "clo3d_tshirt", "tshirt.obj", ts_rest, hari_rest_v, body_faces, base_idx)

    write_obj(DST_JEANS / "jeans.obj", jn_rest, jn_vt, jn_f, jn_ft)
    write_mhclo(DST_JEANS / "jeans.mhclo", "clo3d_jeans", "jeans.obj", jn_rest, hari_rest_v, body_faces, base_idx)

    # Save web-optimized 1024x1024 textures from the CLO3D maps
    # T-shirt: use CLO3D normal_1011 directly + clean neutral jersey base albedo (tinted by hex color in clothing.py)
    Image.open(SRC_DIR / "Tshirt and Jeans_normal_1011.png").convert("RGB").resize((1024, 1024), Image.LANCZOS).save(
        DST_TSHIRT / "tshirt_normal.jpg", quality=88, optimize=True
    )
    # Jeans: real CLO3D washed denim diffuse_1001 + normal_1001
    Image.open(SRC_DIR / "Tshirt and Jeans_diffuse_1001.png").convert("RGB").resize((1024, 1024), Image.LANCZOS).save(
        DST_JEANS / "jeans_albedo.jpg", quality=88, optimize=True
    )
    Image.open(SRC_DIR / "Tshirt and Jeans_normal_1001.png").convert("RGB").resize((1024, 1024), Image.LANCZOS).save(
        DST_JEANS / "jeans_normal.jpg", quality=88, optimize=True
    )
    print("Done!")


if __name__ == "__main__":
    main()
