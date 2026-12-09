"""Fit `assets/clothes/Male_Tshirt/Male_Tshirt.obj` onto Harishankar's Anny/MakeHuman body
and export clean `assets/clothes/tshirt/tshirt.obj` + `tshirt.mhclo` (leaving `jeans/` untouched).

`Male_Tshirt.obj` is a clean single-layer 6-panel mesh (front, back, L/R sleeves, front/back
collar rib) in a ~19-deg A-pose. We raise Harishankar's arms by 28 deg to match the exact sleeve
angle, align & smoothly conform the T-shirt to Harishankar's torso/belly/shoulders, assign
panel-aware Mixamo bone weights (zero armpit wings), inverse-LBS back into rest A-pose, and
bind to MakeHuman `hm08` vertices via `.mhclo`.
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
from scripts.fit_clo3d import smooth_clearance, transfer_and_unpose, vertex_normals, write_mhclo, write_obj

SRC_OBJ = HERE / "assets" / "clothes" / "Male_Tshirt" / "Male_Tshirt.obj"
DST_TSHIRT = HERE / "assets" / "clothes" / "tshirt"


def load_male_tshirt(path: Path):
    """Load Male_Tshirt.obj (cm -> m) and classify its 6 connected components (torso/collar vs sleeves)."""
    vs, vts, faces, fts = [], [], [], []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            vs.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("vt "):
            p = line.split()
            vts.append((float(p[1]), float(p[2])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            vi, ti = [], []
            for tok in toks:
                sp = tok.split("/")
                vi.append(int(sp[0]) - 1)
                ti.append(int(sp[1]) - 1 if len(sp) > 1 and sp[1] else 0)
            for i in range(1, len(vi) - 1):
                faces.append((vi[0], vi[i], vi[i + 1]))
                fts.append((ti[0], ti[i], ti[i + 1]))

    v = np.asarray(vs, dtype=np.float64) * 0.01  # cm -> m
    vt = np.asarray(vts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    ft = np.asarray(fts, dtype=np.int64)

    # Identify sleeve components (the two ~900-vert components whose |mean x| > 0.20 m)
    adj: list[list[int]] = [[] for _ in range(len(v))]
    for a, b, c in f:
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
    comp = np.full(len(v), -1, dtype=np.int32)
    is_sleeve = np.zeros(len(v), dtype=bool)
    cid = 0
    for i in range(len(v)):
        if comp[i] >= 0:
            continue
        st = [i]
        comp[i] = cid
        verts = []
        while st:
            u = st.pop()
            verts.append(u)
            for nb in adj[u]:
                if comp[nb] < 0:
                    comp[nb] = cid
                    st.append(nb)
        arr = np.asarray(verts, dtype=np.int64)
        cx = float(v[arr, 0].mean())
        if abs(cx) > 0.18:
            is_sleeve[arr] = True
        print(f"   component {cid}: {len(arr):4d} v, x_mean={cx:+.3f}, y=[{v[arr,1].min():.3f}, {v[arr,1].max():.3f}] {'[SLEEVE]' if abs(cx) > 0.18 else '[TORSO/COLLAR]'}")
        cid += 1

    return v, f, vt, ft, is_sleeve


def make_cotton_normal_jpg(path: Path, size: int = 512):
    """Generate a subtle tileable cotton jersey knit normal map JPEG."""
    rng = np.random.default_rng(303)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    u = 2.0 * np.pi * x / size
    v = 2.0 * np.pi * y / size
    h = (
        np.sin(u * 96.0) * 0.45
        + np.sin(v * 128.0) * 0.25
        + np.sin(u * 6.0 + v * 5.0) * 0.10
        + rng.normal(0.0, 0.10, (size, size)).astype(np.float32)
    )
    strength = 0.26
    dhdx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dhdy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -dhdx, -dhdy, np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    Image.fromarray(np.clip(nrm * 255.0, 0, 255).astype(np.uint8)).save(path, format="JPEG", quality=88, optimize=True)


def main():
    print("1. Loading Male_Tshirt.obj...")
    ts_v, ts_f, ts_vt, ts_ft, ts_is_sleeve = load_male_tshirt(SRC_OBJ)

    print("2. Building Harishankar rest A-pose (matching Male_Tshirt's natural ~45-deg sleeve drape)...")
    p = load(HERE / "people" / "harishankar.yaml")
    p.outfit.tshirt = None
    p.outfit.pants = None
    p_pose = copy.deepcopy(p)
    p_pose.values = copy.deepcopy(p.values)
    p_pose.values["pose"] = {}
    r_pose = build(p_pose)
    model = load_model("mixamo")
    base_idx = model.base_mesh_vertex_indices.cpu().numpy()
    body_faces = model.faces.cpu().numpy()

    first_gltf = np.zeros(len(base_idx), dtype=np.int64)
    first_gltf[r_pose.vertex_source] = np.arange(len(r_pose.vertex_source))
    hari_rest_v = r_pose.positions[first_gltf]
    hari_pose_v = skin(r_pose)[first_gltf]
    hari_pose_n = vertex_normals(hari_pose_v, body_faces)

    w_all = model.vertex_bone_weights.cpu().numpy()
    i_all = model.vertex_bone_indices.cpu().numpy()
    w_dense = np.zeros((len(base_idx), len(r_pose.bones)), dtype=np.float64)
    np.put_along_axis(w_dense, i_all, w_all, axis=1)
    bone_mats = r_pose.world @ r_pose.inverse_bind

    bidx = {b: i for i, b in enumerate(r_pose.bones)}
    neck_pos = r_pose.world[bidx["mixamorig:Neck"], :3, 3]
    hips_pos = r_pose.world[bidx["mixamorig:Hips"], :3, 3]
    l_arm_pos = r_pose.world[bidx["mixamorig:LeftArm"], :3, 3]

    # Measure Harishankar's torso bounds in this pose
    torso_mask = (hari_pose_v[:, 1] > hips_pos[1] - 0.05) & (hari_pose_v[:, 1] < neck_pos[1] - 0.02) & (np.abs(hari_pose_v[:, 0]) < 0.22)
    ht_v = hari_pose_v[torso_mask]
    ht_cx = float(ht_v[:, 0].mean())
    ht_cz = float(0.5 * (ht_v[:, 2].min() + ht_v[:, 2].max()))
    ht_z_span = float(ht_v[:, 2].max() - ht_v[:, 2].min())
    ht_x_span = float(ht_v[:, 0].max() - ht_v[:, 0].min())

    # Measure Male_Tshirt's torso bounds
    ts_torso = ts_v[~ts_is_sleeve]
    ts_cx = float(ts_torso[:, 0].mean())
    ts_cz = float(0.5 * (ts_torso[:, 2].min() + ts_torso[:, 2].max()))
    ts_z_span = float(ts_torso[:, 2].max() - ts_torso[:, 2].min())
    ts_x_span = float(ts_torso[:, 0].max() - ts_torso[:, 0].min())
    ts_y_top = float(ts_v[:, 1].max())
    ts_y_bot = float(ts_v[:, 1].min())

    # Scale smoothly to fit Harishankar's torso & shoulders with natural ~2.5 cm ease
    sx = (ht_x_span + 0.045) / max(ts_x_span, 0.1)
    sz = (ht_z_span + 0.045) / max(ts_z_span, 0.1)
    # Match collar top cleanly to neck base (~1.535 m), preserving natural ~67 cm shirt length
    target_y_top = float(neck_pos[1]) + 0.012
    sy = 0.96

    print(f"   Align scales: sx={sx:.3f}, sy={sy:.3f}, sz={sz:.3f} (target top y={target_y_top:.3f} m)")
    v = ts_v.copy()
    v[:, 0] = (v[:, 0] - ts_cx) * sx + ht_cx
    v[:, 1] = (v[:, 1] - ts_y_top) * sy + target_y_top
    v[:, 2] = (v[:, 2] - ts_cz) * sz + ht_cz

    # Align sleeve Z center smoothly to Harishankar's upper arm Z (l_arm_pos[2] ~ +0.024)
    slv_z_err = float(l_arm_pos[2]) - float(v[ts_is_sleeve, 2].mean())
    v[:, 2] += slv_z_err * np.clip((np.abs(v[:, 0]) - 0.16) / 0.10, 0.0, 1.0)

    # Gentle welded-seam body-only clearance (keeps all seams closed, zero skin poke-through!)
    v = smooth_clearance(v, ts_f, hari_pose_v, hari_pose_n, min_clear=0.011)

    # Extra radial ease in the lower hem zone so the untucked T-shirt drapes cleanly over the jeans waistband
    hem_zone = np.clip((float(hips_pos[1]) + 0.14 - v[:, 1]) / 0.18, 0.0, 1.0) * (~ts_is_sleeve).astype(np.float64)
    rad = v - np.array([ht_cx, 0.0, ht_cz])[None, :]
    rad[:, 1] = 0.0
    rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
    v = v + rad * (0.012 * hem_zone)[:, None]

    print("3. Transferring panel-aware weights & inverse-LBS into rest A-pose...")
    v_rest = transfer_and_unpose(
        v, ts_f, hari_pose_v, w_dense, bone_mats, r_pose.bones, is_tshirt=True, is_sleeve=ts_is_sleeve
    )

    print("4. Writing assets/clothes/tshirt/tshirt.obj, tshirt.mhclo, tshirt_normal.jpg...")
    DST_TSHIRT.mkdir(parents=True, exist_ok=True)
    write_obj(DST_TSHIRT / "tshirt.obj", v_rest, ts_vt, ts_f, ts_ft)
    write_mhclo(
        DST_TSHIRT / "tshirt.mhclo",
        "male_tshirt",
        "tshirt.obj",
        v_rest,
        hari_rest_v,
        body_faces,
        base_idx,
        body_w_dense=w_dense,
        bones=r_pose.bones,
        is_sleeve=ts_is_sleeve,
    )
    make_cotton_normal_jpg(DST_TSHIRT / "tshirt_normal.jpg")
    print(f"Done! T-shirt y range: [{v_rest[:,1].min():.3f}, {v_rest[:,1].max():.3f}]")


if __name__ == "__main__":
    main()
