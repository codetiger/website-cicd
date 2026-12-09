"""Standard 3D garment fitting (.obj + .mhclo) for MakeHuman hm08 / Anny bodies.

Fits MakeHuman Community `.mhclo` clothing assets (`tshirt/` and `jeans/` under
`human/assets/clothes/`) onto any Anny/MakeHuman body shape using exact barycentric
bindings, axis scaling (`x_scale`, `y_scale`, `z_scale`), bone weight transfer,
and native `delete_verts` body culling.
"""
from __future__ import annotations

import dataclasses
import io
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "clothes"


@dataclasses.dataclass
class GarmentMesh:
    name: str
    positions: np.ndarray  # (V, 3)
    normals: np.ndarray  # (V, 3)
    uvs: np.ndarray  # (V, 2)
    colors: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3) uint32
    joints: np.ndarray  # (V, k) uint16
    weights: np.ndarray  # (V, k) float32
    material: dict  # {color, rough, metal, base_color_img, base_color_mime, normal_img, normal_mime, normal_scale, double_sided}


def _srgb_to_linear_rgb(hex_color: str) -> tuple[float, float, float]:
    c = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(a) for a in lin)


def _hex_to_rgb_f(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _load_obj(path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Load Wavefront .obj -> (n_verts, uvs, tri_v, tri_vt) with quad/n-gon fan triangulation."""
    n_v = 0
    vts: list[tuple[float, float]] = []
    tri_v: list[tuple[int, int, int]] = []
    tri_vt: list[tuple[int, int, int]] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("v "):
            n_v += 1
        elif s.startswith("vt "):
            p = s.split()
            vts.append((float(p[1]), float(p[2])))
        elif s.startswith("f "):
            toks = s.split()[1:]
            vs, ts = [], []
            for tok in toks:
                parts = tok.split("/")
                vi = int(parts[0])
                vi = vi - 1 if vi > 0 else n_v + vi
                vs.append(vi)
                if len(parts) > 1 and parts[1]:
                    ti = int(parts[1])
                    ti = ti - 1 if ti > 0 else len(vts) + ti
                else:
                    ti = 0
                ts.append(ti)
            for i in range(1, len(vs) - 1):
                tri_v.append((vs[0], vs[i], vs[i + 1]))
                tri_vt.append((ts[0], ts[i], ts[i + 1]))
    uv_arr = np.asarray(vts, dtype=np.float64) if vts else np.zeros((1, 2), dtype=np.float64)
    return n_v, uv_arr, np.asarray(tri_v, dtype=np.int64), np.asarray(tri_vt, dtype=np.int64)


@dataclasses.dataclass
class _Mhclo:
    scales: dict[str, tuple[int, int, float]]  # 'x'/'y'/'z' -> (v1, v2, denom)
    v_idx: np.ndarray  # (N, 3) hm08 vertex indices
    v_w: np.ndarray  # (N, 3) barycentric weights
    v_off: np.ndarray  # (N, 3) offsets in MakeHuman decimetres
    delete_verts: set[int]


def _load_mhclo(path: Path) -> _Mhclo:
    scales: dict[str, tuple[int, int, float]] = {}
    v_idx: list[tuple[int, int, int]] = []
    v_w: list[tuple[float, float, float]] = []
    v_off: list[tuple[float, float, float]] = []
    delete_verts: set[int] = set()
    mode = "header"

    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        key = parts[0]
        if key in ("x_scale", "y_scale", "z_scale"):
            scales[key[0]] = (int(parts[1]), int(parts[2]), float(parts[3]))
            continue
        if key == "verts":
            mode = "verts"
            continue
        if key == "delete_verts":
            mode = "delete_verts"
            continue
        if mode == "verts":
            if len(parts) == 1 and parts[0].isdigit():
                i0 = int(parts[0])
                v_idx.append((i0, i0, i0))
                v_w.append((1.0, 0.0, 0.0))
                v_off.append((0.0, 0.0, 0.0))
            elif len(parts) >= 9 and parts[0].isdigit():
                v_idx.append((int(parts[0]), int(parts[1]), int(parts[2])))
                v_w.append((float(parts[3]), float(parts[4]), float(parts[5])))
                v_off.append((float(parts[6]), float(parts[7]), float(parts[8])))
        elif mode == "delete_verts":
            i = 0
            while i < len(parts):
                if i + 2 < len(parts) and parts[i + 1] == "-":
                    a, b = int(parts[i]), int(parts[i + 2])
                    delete_verts.update(range(a, b + 1))
                    i += 3
                elif parts[i].isdigit():
                    delete_verts.add(int(parts[i]))
                    i += 1
                else:
                    i += 1

    return _Mhclo(
        scales=scales,
        v_idx=np.asarray(v_idx, dtype=np.int64),
        v_w=np.asarray(v_w, dtype=np.float64),
        v_off=np.asarray(v_off, dtype=np.float64),
        delete_verts=delete_verts,
    )


def _base_obj_verts() -> np.ndarray:
    """Load MakeHuman hm08 base.obj vertex positions (in decimetres) for resolving any helper indices."""
    import anny

    base_obj = Path(anny.__file__).parent / "data" / "mpfb2" / "3dobjs" / "base.obj"
    return np.asarray(
        [[float(x) for x in l.split()[1:4]] for l in base_obj.read_text().splitlines() if l.startswith("v ")],
        dtype=np.float64,
    )


def _neighbors(n_verts: int, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e0 = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    e1 = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    keys = e0.astype(np.int64) * n_verts + e1.astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    e0, e1 = e0[uniq], e1[uniq]
    deg = np.bincount(e0, minlength=n_verts).astype(np.float64)
    return e0, e1, np.maximum(deg, 1.0)


def _smooth_weights(w: np.ndarray, f: np.ndarray, iters: int = 3, lam: float = 0.30) -> np.ndarray:
    e0, e1, deg = _neighbors(len(w), f)
    out = w.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        np.add.at(acc, e0, out[e1])
        out = out + lam * (acc / deg[:, None] - out)
    out = np.maximum(out, 0.0)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def _top_k_weights(w_dense: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-w_dense, axis=1)[:, :k]
    weights = np.take_along_axis(w_dense, order, 1)
    weights = np.maximum(weights, 0.0)
    s = weights.sum(axis=1, keepdims=True)
    weights = np.where(s > 1e-12, weights / np.maximum(s, 1e-12), 0.0)
    joints = order.astype(np.uint16)
    joints[weights == 0] = 0
    return joints, weights.astype(np.float32)


def _cotton_jersey_jpg(hex_color: str, size: int = 256) -> bytes:
    """Generate a subtle tileable cotton jersey knit albedo JPEG tinted to `hex_color`."""
    rng = np.random.default_rng(101)
    base = _hex_to_rgb_f(hex_color) * 255.0
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    u = 2.0 * np.pi * x / size
    v = 2.0 * np.pi * y / size
    knit = np.sin(u * 48.0) * 0.4 + np.sin(v * 64.0) * 0.25 + rng.normal(0.0, 0.14, (size, size)).astype(np.float32)
    albedo = np.clip(base[None, None, :] * (1.0 + 0.035 * knit[:, :, None]), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(albedo).save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue()


def _tinted_jeans_jpg(albedo_path: Path, hex_color: str) -> bytes:
    """Apply optional subtle denim tint while preserving gold contrast stitching, button, and rivets."""
    raw_bytes = albedo_path.read_bytes()
    if hex_color.lower() in ("#ffffff", "#2b4263", "#2d3b4e"):
        return raw_bytes
    img = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    # Detect denim pixels (blue-ish / low saturation dark) vs warm gold stitching/metal button
    is_stitch = (img[:, :, 0] > img[:, :, 2] + 0.08) & (img[:, :, 1] > img[:, :, 2] + 0.03)
    target = _hex_to_rgb_f(hex_color)
    denim_mean = np.maximum(img[~is_stitch].mean(axis=0), 0.05)
    ratio = np.clip(target / denim_mean, 0.35, 2.2)
    tinted = np.where(is_stitch[:, :, None], img, np.clip(img * ratio[None, None, :], 0.0, 1.0))
    buf = io.BytesIO()
    Image.fromarray(np.clip(tinted * 255.0, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue()


def _fit_mhclo_garment(
    name: str,
    obj_path: Path,
    mhclo_path: Path,
    body_v: np.ndarray,
    w_dense: np.ndarray,
    base_mesh_indices: np.ndarray,
    k: int,
    material: dict,
    extra_offset_m: float = 0.0,
) -> tuple[GarmentMesh, np.ndarray]:
    """Fit a MakeHuman .obj + .mhclo garment onto `body_v` (glTF metres) and transfer skinning weights."""
    n_v, obj_uvs, tri_v, tri_vt = _load_obj(obj_path)
    clo = _load_mhclo(mhclo_path)
    if len(clo.v_idx) != n_v:
        raise ValueError(f"{mhclo_path.name}: vertex count {len(clo.v_idx)} != {obj_path.name} ({n_v})")

    # Map MakeHuman hm08 vertex index -> Anny body vertex index
    mh_to_anny = {int(mh_i): int(a_i) for a_i, mh_i in enumerate(base_mesh_indices)}

    # Resolve any helper indices (not in body) to their nearest body vertex + template delta
    unique_refs = np.unique(clo.v_idx)
    missing = [int(i) for i in unique_refs if int(i) not in mh_to_anny]
    helper_map: dict[int, tuple[int, np.ndarray]] = {}
    if missing:
        bv_dm = _base_obj_verts()
        body_dm = bv_dm[base_mesh_indices]
        for mi in missing:
            d2 = np.sum((body_dm - bv_dm[mi][None, :]) ** 2, axis=1)
            nn_anny = int(np.argmin(d2))
            delta_dm = bv_dm[mi] - body_dm[nn_anny]
            helper_map[mi] = (nn_anny, delta_dm)

    # Compute x/y/z scale factors in MakeHuman decimetres (body_v is in metres -> * 10)
    scale_vec = np.ones(3, dtype=np.float64)
    for axis, key in enumerate(("x", "y", "z")):
        if key in clo.scales:
            v1, v2, denom = clo.scales[key]
            a1, a2 = mh_to_anny[v1], mh_to_anny[v2]
            dist_dm = abs(float(body_v[a1, axis] - body_v[a2, axis])) * 10.0
            scale_vec[axis] = dist_dm / max(denom, 1e-6)

    # Compute fitted vertex positions & transferred bone weights
    fitted_v = np.zeros((n_v, 3), dtype=np.float64)
    fitted_w = np.zeros((n_v, w_dense.shape[1]), dtype=np.float64)
    for slot in range(3):
        refs = clo.v_idx[:, slot]
        ws = clo.v_w[:, slot]
        anny_ids = np.empty(n_v, dtype=np.int64)
        extra_dm = np.zeros((n_v, 3), dtype=np.float64)
        for i, r in enumerate(refs):
            ri = int(r)
            if ri in mh_to_anny:
                anny_ids[i] = mh_to_anny[ri]
            else:
                a_id, d_dm = helper_map[ri]
                anny_ids[i] = a_id
                extra_dm[i] = d_dm
        fitted_v += ws[:, None] * (body_v[anny_ids] + (extra_dm * scale_vec[None, :]) * 0.1)
        fitted_w += ws[:, None] * w_dense[anny_ids]

    fitted_v += (clo.v_off * scale_vec[None, :]) * 0.1

    # Optional tiny outward ease (e.g. +2 mm so jeans waistband sits cleanly over tucked T-shirt hem)
    if extra_offset_m != 0.0:
        nrm_raw = _vertex_normals(fitted_v, tri_v)
        fitted_v = fitted_v + nrm_raw * extra_offset_m

    # Smooth bone weights across welded garment seam topology so armhole & side seams stay closed when posing
    q_pts = np.round(fitted_v * 300.0).astype(np.int64)  # ~3.3 mm weld across panel seams
    _, inv_q = np.unique(q_pts, axis=0, return_inverse=True)
    n_q = int(inv_q.max()) + 1
    w_q = np.zeros((n_q, fitted_w.shape[1]), dtype=np.float64)
    cnt_q = np.bincount(inv_q, minlength=n_q).astype(np.float64)
    np.add.at(w_q, inv_q, fitted_w)
    w_q /= np.maximum(cnt_q[:, None], 1.0)
    w_q = _smooth_weights(w_q, inv_q[tri_v], iters=3, lam=0.35)
    fitted_w = w_q[inv_q]

    # Split vertices along UV seams (matching build.py's convention)
    pairs = np.stack([tri_v.ravel(), tri_vt.ravel()], axis=1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    v_src, vt_src = uniq[:, 0], uniq[:, 1]
    faces_out = inv.reshape(-1, 3).astype(np.uint32)

    normals_unsplit = _vertex_normals(fitted_v, tri_v)
    pos_out = fitted_v[v_src]
    nrm_out = normals_unsplit[v_src]
    uv_out = np.stack([obj_uvs[vt_src, 0], 1.0 - obj_uvs[vt_src, 1]], axis=1).astype(np.float32)
    col_out = np.ones((len(v_src), 3), dtype=np.float32)
    joints_out, weights_out = _top_k_weights(fitted_w[v_src], k)

    # Build clean interior body culling mask so covered skin never pokes through while openings stay intact
    culled = np.zeros(len(body_v), dtype=bool)
    for mh_i in clo.delete_verts:
        if mh_i in mh_to_anny:
            culled[mh_to_anny[mh_i]] = True

    y_lo = float(np.percentile(fitted_v[:, 1], 1))
    y_hi = float(np.percentile(fitted_v[:, 1], 99))
    if name == "tshirt":
        # Cull covered torso interior (leaving 4.5 cm margin at collar, 4 cm at bottom hem, and leaving arms/sleeves intact)
        culled |= (body_v[:, 1] > y_lo + 0.040) & (body_v[:, 1] < y_hi - 0.055) & (np.abs(body_v[:, 0]) < 0.24)
    elif name == "pants":
        # Cull covered pelvis & legs interior (leaving 6 cm safety margin above ankle hems so feet/ankles never show a gap)
        culled |= (body_v[:, 1] > y_lo + 0.060) & (body_v[:, 1] < y_hi - 0.030) & (np.abs(body_v[:, 0]) < 0.34)

    garment = GarmentMesh(
        name=name,
        positions=pos_out,
        normals=nrm_out,
        uvs=uv_out,
        colors=col_out,
        faces=faces_out,
        joints=joints_out,
        weights=weights_out,
        material=material,
    )
    return garment, culled


def build_outfit(
    body_v: np.ndarray,
    w_all: np.ndarray,
    i_all: np.ndarray,
    n_bones: int,
    base_mesh_indices: np.ndarray,
    k: int,
    tshirt_color: str | None = None,
    pants_color: str | None = None,
) -> tuple[list[GarmentMesh], np.ndarray]:
    """Fit requested standard .mhclo garments and return (garments, culled_body_vertex_mask)."""
    if not tshirt_color and not pants_color:
        return [], np.zeros(len(body_v), dtype=bool)

    w_dense = np.zeros((len(body_v), n_bones), dtype=np.float64)
    np.put_along_axis(w_dense, i_all, w_all, axis=1)

    garments: list[GarmentMesh] = []
    culled = np.zeros(len(body_v), dtype=bool)

    if tshirt_color:
        ts_dir = ASSETS_DIR / "tshirt"
        mat = {
            "color": _srgb_to_linear_rgb("#ffffff"),
            "rough": 0.88,
            "metal": 0.0,
            "base_color_img": _cotton_jersey_jpg(tshirt_color),
            "base_color_mime": "image/jpeg",
            "normal_img": (ts_dir / "tshirt_normal.jpg").read_bytes(),
            "normal_mime": "image/jpeg",
            "normal_scale": 0.75,
            "double_sided": True,
        }
        g, mask = _fit_mhclo_garment(
            "tshirt",
            ts_dir / "tshirt.obj",
            ts_dir / "tshirt.mhclo",
            body_v,
            w_dense,
            base_mesh_indices,
            k,
            mat,
            extra_offset_m=0.0,
        )
        garments.append(g)
        culled |= mask

    if pants_color:
        jn_dir = ASSETS_DIR / "jeans"
        mat = {
            "color": _srgb_to_linear_rgb("#ffffff"),
            "rough": 0.90,
            "metal": 0.0,
            "base_color_img": _tinted_jeans_jpg(jn_dir / "jeans_albedo.jpg", pants_color),
            "base_color_mime": "image/jpeg",
            "normal_img": (jn_dir / "jeans_normal.jpg").read_bytes(),
            "normal_mime": "image/jpeg",
            "normal_scale": 0.75,
            "double_sided": True,
        }
        g, mask = _fit_mhclo_garment(
            "pants",
            jn_dir / "jeans.obj",
            jn_dir / "jeans.mhclo",
            body_v,
            w_dense,
            base_mesh_indices,
            k,
            mat,
            extra_offset_m=0.0,
        )
        garments.append(g)
        culled |= mask

    return garments, culled
