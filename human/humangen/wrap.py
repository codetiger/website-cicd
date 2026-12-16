"""Wrap any external Mixamo-rigged .glb for the 3D room.

Normalises bone names (`mixamorig:*`), bakes any armature/parent transforms into metres
(Y up, facing +z, soles on y = 0, root over x = z = 0), fits the Jolt ragdoll from
`ragdoll.yaml`, and writes `asset.extras.ragdoll` into the output .glb while preserving
every original mesh, material, texture, UV, and morph target.

Usage:
    .venv/bin/python -m humangen wrap input.glb -o ../public/humans/harishankar_pixar.glb
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

from .gltf import mat_to_trs
from .ragdoll import PREFIX, build_ragdoll, load_table

# glTF component types -> numpy dtype
_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _read_glb(path: Path) -> tuple[dict, bytearray]:
    raw = path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a glTF 2.0 .glb")
    jlen, jtype = struct.unpack("<I4s", raw[12:20])
    if jtype != b"JSON":
        raise ValueError(f"{path}: missing JSON chunk")
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    if off < len(raw):
        blen, btype = struct.unpack("<I4s", raw[off : off + 8])
        if btype != b"BIN\x00":
            raise ValueError(f"{path}: expected BIN chunk")
        blob = bytearray(raw[off + 8 : off + 8 + blen])
    else:
        blob = bytearray()
    return doc, blob


def _write_glb(doc: dict, blob: bytearray, path: Path) -> int:
    while len(blob) % 4:
        blob.append(0)
    if doc.get("buffers"):
        doc["buffers"][0]["byteLength"] = len(blob)
    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(jb), b"JSON"))
        f.write(jb)
        f.write(struct.pack("<I4s", len(blob), b"BIN\x00"))
        f.write(blob)
    return total


def _read_accessor(doc: dict, blob: bytearray, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = _COMP_DTYPE[acc["componentType"]]
    ncomp = _TYPE_COUNT[acc["type"]]
    count = acc["count"]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride")
    item_bytes = np.dtype(dtype).itemsize * ncomp
    if stride and stride != item_bytes:
        out = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            start = off + i * stride
            out[i] = np.frombuffer(blob, dtype=dtype, count=ncomp, offset=start)
    else:
        out = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=off).reshape(count, ncomp).copy()
    if acc.get("normalized"):
        if dtype == np.uint8:
            out = out.astype(np.float32) / 255.0
        elif dtype == np.uint16:
            out = out.astype(np.float32) / 65535.0
    if acc["type"] == "MAT4":
        # glTF stores matrices column-major -> transpose to row-major (N, 4, 4)
        out = out.reshape(count, 4, 4).transpose(0, 2, 1)
    elif ncomp == 1:
        out = out.reshape(count)
    return out


def _write_accessor_inplace(doc: dict, blob: bytearray, acc_idx: int, arr: np.ndarray) -> None:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = _COMP_DTYPE[acc["componentType"]]
    ncomp = _TYPE_COUNT[acc["type"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    if acc["type"] == "MAT4":
        data = np.ascontiguousarray(arr.transpose(0, 2, 1), dtype=dtype)
    else:
        data = np.ascontiguousarray(arr, dtype=dtype)
    stride = bv.get("byteStride")
    item_bytes = np.dtype(dtype).itemsize * ncomp
    if stride and stride != item_bytes:
        flat = data.reshape(len(data), ncomp)
        for i in range(len(flat)):
            raw = flat[i].tobytes()
            blob[off + i * stride : off + i * stride + item_bytes] = raw
    else:
        raw = data.tobytes()
        blob[off : off + len(raw)] = raw
    if "min" in acc and "max" in acc and acc["type"] != "MAT4":
        flat = data.reshape(len(data), -1)
        acc["min"] = [float(x) for x in flat.min(0)]
        acc["max"] = [float(x) for x in flat.max(0)]


def _node_local(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        m[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    if "scale" in node:
        m[:3, :3] = m[:3, :3] * np.array(node["scale"], dtype=np.float64)[None, :]
    if "translation" in node:
        m[:3, 3] = node["translation"]
    return m


def _normalize_mixamo_name(name: str, known_bones: set[str]) -> str:
    """Normalize Mixamo bone names (`mixamorigHips`, `mixamorig_Hips`, `Hips`, `mixamorig:Hips`) -> `mixamorig:Hips`."""
    s = name.strip()
    s = re.sub(r"^mixamorig[:_.\-]?", "", s, flags=re.IGNORECASE)
    # Strip Blender duplicate suffix like .001
    s = re.sub(r"\.\d+$", "", s)
    if s in known_bones:
        return PREFIX + s
    # Case-insensitive match
    low = {b.lower(): b for b in known_bones}
    if s.lower() in low:
        return PREFIX + low[s.lower()]
    return name


def wrap_glb(
    src_path: Path,
    out_path: Path,
    target_height: float | None = 1.72,
    mass_kg: float = 75.0,
    yaw_deg: float = 0.0,
) -> dict:
    """Wrap an external Mixamo-rigged .glb with normalised scale/origin and a Jolt ragdoll."""
    doc, blob = _read_glb(src_path)
    skins = doc.get("skins") or []
    if not skins:
        raise ValueError(f"{src_path}: no skin found (rig the character to Mixamo first)")
    skin = skins[0]
    joint_nodes: list[int] = list(skin["joints"])
    nodes = doc["nodes"]

    # Build parent map & world transforms
    parent_of = {i: -1 for i in range(len(nodes))}
    for pi, n in enumerate(nodes):
        for ci in n.get("children") or []:
            parent_of[ci] = pi

    world = [None] * len(nodes)

    def get_world(i: int) -> np.ndarray:
        if world[i] is None:
            loc = _node_local(nodes[i])
            p = parent_of[i]
            world[i] = loc if p < 0 else get_world(p) @ loc
        return world[i]

    for i in range(len(nodes)):
        get_world(i)

    # Normalize Mixamo joint names
    parts_table, _ = load_table()
    known_bones = {b for p in parts_table for b in p["bones"]}
    joint_names = [_normalize_mixamo_name(nodes[ni].get("name", f"bone_{ni}"), known_bones) for ni in joint_nodes]
    for ni, jname in zip(joint_nodes, joint_names):
        nodes[ni]["name"] = jname

    # Find skinned mesh nodes
    mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n and n.get("skin", -1) == 0]
    if not mesh_nodes:
        mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n]
    if not mesh_nodes:
        raise ValueError(f"{src_path}: no mesh nodes found")

    # Read rest-pose world positions across all primitives to compute height, soles, and root offset
    all_world_pos = []
    for mn in mesh_nodes:
        mw = world[mn]
        mesh = doc["meshes"][nodes[mn]["mesh"]]
        for prim in mesh["primitives"]:
            p = _read_accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
            pw = (p @ mw[:3, :3].T) + mw[:3, 3]
            all_world_pos.append(pw)
    pts_all = np.vstack(all_world_pos)
    cur_height = float(pts_all[:, 1].max() - pts_all[:, 1].min())
    scale = (target_height / cur_height) if (target_height and cur_height > 1e-4) else 1.0

    # Optional yaw rotation (e.g. --yaw 180 if exported facing -z)
    a = np.deg2rad(yaw_deg)
    ca, sa = float(np.cos(a)), float(np.sin(a))
    R_yaw = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)

    # Root bone position (Hips) for x/z centering
    hips_j = next((j for j, nm in enumerate(joint_names) if nm == PREFIX + "Hips"), 0)
    hips_w = world[joint_nodes[hips_j]][:3, 3]

    pts_rot = (pts_all * scale) @ R_yaw.T
    hips_rot = (hips_w * scale) @ R_yaw.T
    shift = np.array([-hips_rot[0], -float(pts_rot[:, 1].min()), -hips_rot[2]], dtype=np.float64)

    # Global rigid+scale similarity transform T_glob: p' = (p * scale) @ R_yaw.T + shift
    T_glob = np.eye(4, dtype=np.float64)
    T_glob[:3, :3] = R_yaw * scale
    T_glob[:3, 3] = shift

    # Bake T_glob * mesh_world into every mesh primitive's POSITION (and normals / morph targets!)
    # and set mesh node transforms to identity so CharacterView/GLTFLoader stay clean.
    baked_pos_list = []
    baked_j_list = []
    baked_w_list = []
    visited_pos_acc: set[int] = set()
    visited_nrm_acc: set[int] = set()
    visited_tgt_acc: set[int] = set()

    for mn in mesh_nodes:
        M_mesh = T_glob @ world[mn]
        M_nrm = np.linalg.inv(M_mesh[:3, :3]).T
        mesh = doc["meshes"][nodes[mn]["mesh"]]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            p_acc = attrs["POSITION"]
            p = _read_accessor(doc, blob, p_acc).astype(np.float64)
            p_new = (p @ M_mesh[:3, :3].T) + M_mesh[:3, 3]
            if p_acc not in visited_pos_acc:
                _write_accessor_inplace(doc, blob, p_acc, p_new)
                visited_pos_acc.add(p_acc)
            if "NORMAL" in attrs and attrs["NORMAL"] not in visited_nrm_acc:
                n_acc = attrs["NORMAL"]
                n = _read_accessor(doc, blob, n_acc).astype(np.float64)
                n_new = n @ M_nrm.T
                n_new /= np.maximum(np.linalg.norm(n_new, axis=1, keepdims=True), 1e-8)
                _write_accessor_inplace(doc, blob, n_acc, n_new)
                visited_nrm_acc.add(n_acc)
            for tgt in prim.get("targets") or []:
                if "POSITION" in tgt and tgt["POSITION"] not in visited_tgt_acc:
                    ta = tgt["POSITION"]
                    if "bufferView" in doc["accessors"][ta]:
                        d = _read_accessor(doc, blob, ta).astype(np.float64)
                        d_new = d @ M_mesh[:3, :3].T
                        _write_accessor_inplace(doc, blob, ta, d_new)
                    visited_tgt_acc.add(ta)

            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                jj = _read_accessor(doc, blob, attrs["JOINTS_0"]).astype(np.int64)
                ww = _read_accessor(doc, blob, attrs["WEIGHTS_0"]).astype(np.float64)
                baked_pos_list.append(p_new)
                baked_j_list.append(jj)
                baked_w_list.append(ww)

    # Compute pure-rotation+translation rest world matrices for every joint (no scale on bones!)
    rest_world = np.zeros((len(joint_nodes), 4, 4), dtype=np.float64)
    for j, ni in enumerate(joint_nodes):
        jw = T_glob @ world[ni]
        t_j, q_j = mat_to_trs(jw)
        # Reconstruct orthonormal rigid matrix
        x, y, z, w = q_j
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R
        M[:3, 3] = t_j
        rest_world[j] = M

    # Update joint nodes' local TRS relative to their parent joint, and detach root joint directly under scene
    joint_set = set(joint_nodes)
    joint_to_idx = {ni: j for j, ni in enumerate(joint_nodes)}
    root_joints = [ni for ni in joint_nodes if parent_of[ni] not in joint_set]

    for j, ni in enumerate(joint_nodes):
        p = parent_of[ni]
        if p in joint_to_idx:
            loc = np.linalg.inv(rest_world[joint_to_idx[p]]) @ rest_world[j]
        else:
            loc = rest_world[j]
        t_l, q_l = mat_to_trs(loc)
        nodes[ni].pop("matrix", None)
        nodes[ni].pop("scale", None)
        nodes[ni]["translation"] = t_l
        nodes[ni]["rotation"] = q_l

    # Reset mesh node transforms to identity and place root joints + mesh nodes directly in the scene
    for mn in mesh_nodes:
        nodes[mn].pop("matrix", None)
        nodes[mn].pop("translation", None)
        nodes[mn].pop("rotation", None)
        nodes[mn].pop("scale", None)
    scene = doc["scenes"][doc.get("scene", 0)]
    scene["nodes"] = list(dict.fromkeys([*root_joints, *mesh_nodes]))
    if "skeleton" in skin:
        skin["skeleton"] = root_joints[0]

    # Recompute inverseBindMatrices = inv(rest_world) so skinning matches rest pose exactly
    if "inverseBindMatrices" in skin:
        inv_bind = np.linalg.inv(rest_world)
        _write_accessor_inplace(doc, blob, skin["inverseBindMatrices"], inv_bind)

    # Prepare vertices & bone weights for build_ragdoll:
    # Any extra leaf bones not in ragdoll.yaml (e.g. HeadTop_End, LeftToe_End, *4) roll up to their nearest mapped parent.
    all_pos = np.vstack(baked_pos_list)
    all_j = np.vstack(baked_j_list)
    all_w = np.vstack(baked_w_list)

    rag_bones = {PREFIX + b for p in parts_table for b in p["bones"]}
    keep_j = [j for j, nm in enumerate(joint_names) if nm in rag_bones]
    keep_map = {j: idx for idx, j in enumerate(keep_j)}

    remap = np.zeros(len(joint_nodes), dtype=np.int64)
    for j, ni in enumerate(joint_nodes):
        cur = ni
        while cur >= 0 and (cur not in joint_to_idx or joint_to_idx[cur] not in keep_map):
            cur = parent_of[cur]
        remap[j] = keep_map[joint_to_idx[cur]] if (cur >= 0 and cur in joint_to_idx and joint_to_idx[cur] in keep_map) else 0

    rag_j = remap[np.clip(all_j, 0, len(joint_nodes) - 1)]
    rag_names = [joint_names[j] for j in keep_j]
    rag_world = rest_world[keep_j].copy()

    # Mixamo T-poses often have near-straight knees/elbows (<5 deg); nudge the ragdoll-only joint
    # position slightly in anatomically correct bend direction (+z for knees, -z for elbows) so
    # ragdoll.py reliably detects the hinge axis without altering the exported mesh or skeleton.
    r_idx = {nm: i for i, nm in enumerate(rag_names)}
    for mid, parent_b, child_b, nudge_z in (
        ("LeftLeg", "LeftUpLeg", "LeftFoot", 0.03),
        ("RightLeg", "RightUpLeg", "RightFoot", 0.03),
        ("LeftForeArm", "LeftArm", "LeftHand", -0.03),
        ("RightForeArm", "RightArm", "RightHand", -0.03),
    ):
        if all((PREFIX + b) in r_idx for b in (mid, parent_b, child_b)):
            im, ip, ic = r_idx[PREFIX + mid], r_idx[PREFIX + parent_b], r_idx[PREFIX + child_b]
            v1 = rag_world[im, :3, 3] - rag_world[ip, :3, 3]
            v2 = rag_world[ic, :3, 3] - rag_world[im, :3, 3]
            cos_a = np.clip(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8), -1.0, 1.0)
            if np.degrees(np.arccos(cos_a)) < 6.0:
                rag_world[im, 2, 3] += nudge_z

    ragdoll = build_ragdoll(all_pos, rag_j, all_w, rag_names, rag_world, mass_kg)
    doc.setdefault("asset", {}).setdefault("extras", {})["ragdoll"] = ragdoll
    doc["asset"]["extras"]["wrapped_from"] = str(src_path.name)

    size = _write_glb(doc, blob, out_path)
    final_h = float(all_pos[:, 1].max() - all_pos[:, 1].min())
    return {
        "size_bytes": size,
        "vertices": len(all_pos),
        "bones": len(joint_nodes),
        "ragdoll_parts": len(ragdoll["parts"]),
        "height_m": round(final_h, 4),
        "mass_kg": mass_kg,
    }
