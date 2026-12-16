"""Normalise a Mixamo-rigged .glb and inject its Jolt ragdoll into `asset.extras.ragdoll`.

Normalises bone names (`mixamorig:*`), bakes any armature/parent transforms into metres
(Y up, facing +z, soles on y = 0, root over x = z = 0), fits the Jolt ragdoll from
`human/ragdoll.yaml`, and writes `asset.extras.ragdoll` into the output .glb while
preserving every original mesh, material, texture, UV, and morph target.

Usage:
    human/.venv/bin/python human/scripts/wrap_ragdoll.py input.glb -o public/humans/harishankar.glb
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
import yaml

TABLE = Path(__file__).resolve().parent.parent / "ragdoll.yaml"
PREFIX = "mixamorig:"
SHAPES = ("capsule-along", "capsule-across", "capsule-up", "box")
X, Y, Z = np.eye(3)
MIN_HINGE_REST = 5.0

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class RagdollError(ValueError):
    pass


def mat_to_trs(m: np.ndarray) -> tuple[list[float], list[float]]:
    """Translation and quaternion (x, y, z, w) of a rigid 4x4 matrix."""
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
    x = np.copysign(x, r[2, 1] - r[1, 2])
    y = np.copysign(y, r[0, 2] - r[2, 0])
    z = np.copysign(z, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return [float(a) for a in m[:3, 3]], [float(a) for a in q / np.linalg.norm(q)]


def _mirror(p: dict) -> dict:
    def side(s: str) -> str:
        return s[:-2] + ".R" if s.endswith(".L") else s

    q = dict(p, name=side(p["name"]), bones=[b.replace("Left", "Right") for b in p["bones"]])
    if "parent" in p:
        q["parent"] = side(p["parent"])
    return q


def load_table(path: Path = TABLE) -> tuple[list[dict], str]:
    text = path.read_text()
    data = yaml.safe_load(text) or {}
    if data.get("version") != 1:
        raise RagdollError(f"{path}: version must be 1")
    parts: list[dict] = []
    for p in data.get("parts") or []:
        parts.append(p)
        if p["name"].endswith(".L"):
            parts.append(_mirror(p))
    names = [p["name"] for p in parts]
    for i, p in enumerate(parts):
        if p.get("shape") not in SHAPES:
            raise RagdollError(f"{path}: {p['name']}: shape must be one of {', '.join(SHAPES)}")
        if "parent" in p and p["parent"] not in names[:i]:
            raise RagdollError(f"{path}: {p['name']}: parent {p['parent']!r} must be a part listed before it")
        if ("parent" in p) != ("joint" in p):
            raise RagdollError(f"{path}: {p['name']}: every part but the root has a parent and a joint")
    if sum(1 for p in parts if "parent" not in p) != 1:
        raise RagdollError(f"{path}: exactly one part (the root) has no parent")
    total = sum(float(p["mass"]) for p in parts)
    if abs(total - 1) > 1e-3:
        raise RagdollError(f"{path}: the mass shares add up to {total:.4f}, not 1")
    return parts, text


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _rotate(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))


def _square(axis: np.ndarray, to: np.ndarray) -> np.ndarray:
    return _unit(axis - np.dot(axis, to) * to)


def _quat(m: np.ndarray) -> list[float]:
    full = np.eye(4)
    full[:3, :3] = m
    return mat_to_trs(full)[1]


def _round(v) -> list[float]:
    return [round(float(a), 5) for a in v]


def _fit(kind: str, v: np.ndarray, head: np.ndarray, d: np.ndarray) -> dict:
    pct = np.percentile
    if kind == "capsule-along":
        rel = v - head
        t = rel @ d
        perp = rel - np.outer(t, d)
        lo, hi = pct(t, 2), pct(t, 98)
        mid = (t > lo + 0.2 * (hi - lo)) & (t < hi - 0.2 * (hi - lo))
        c = perp[mid].mean(0) if mid.sum() > 10 else perp.mean(0)
        r = float(pct(np.linalg.norm(perp - c, axis=1), 60))
        a, b = lo + r, hi - r
        if b < a:
            a = b = (lo + hi) / 2
        return {"type": "capsule", "a": _round(c + a * d), "b": _round(c + b * d), "r": round(r, 5)}
    if kind == "capsule-across":
        x0, x1 = pct(v[:, 0], 2), pct(v[:, 0], 98)
        y = (pct(v[:, 1], 5) + pct(v[:, 1], 95)) / 2
        z0, z1 = pct(v[:, 2], 5), pct(v[:, 2], 95)
        r = (z1 - z0) / 2
        a, b = x0 + r, x1 - r
        if b < a:
            a = b = (x0 + x1) / 2
        zc = (z0 + z1) / 2
        return {"type": "capsule", "a": _round(np.array([a, y, zc]) - head), "b": _round(np.array([b, y, zc]) - head), "r": round(float(r), 5)}
    if kind == "capsule-up":
        xc = (pct(v[:, 0], 2) + pct(v[:, 0], 98)) / 2
        zc = (pct(v[:, 2], 2) + pct(v[:, 2], 98)) / 2
        r = max(pct(v[:, 0], 98) - pct(v[:, 0], 2), pct(v[:, 2], 98) - pct(v[:, 2], 2)) / 2 * 0.95
        y0, y1 = pct(v[:, 1], 2) + r, v[:, 1].max() - r
        if y1 < y0:
            y0 = y1 = (y0 + y1) / 2
        return {"type": "capsule", "a": _round(np.array([xc, y0, zc]) - head), "b": _round(np.array([xc, y1, zc]) - head), "r": round(float(r), 5)}
    fwd = _unit(d * [1, 0, 1])
    side = np.cross(Y, fwd)
    m = np.stack([side, Y, fwd], 1)
    local = v @ m
    lo = np.array([pct(local[:, 0], 1), local[:, 1].min(), pct(local[:, 2], 0.5)])
    hi = np.array([pct(local[:, 0], 99), pct(local[:, 1], 99), local[:, 2].max()])
    centre = m @ ((lo + hi) / 2)
    return {"type": "box", "center": _round(centre - head), "rotation": _round(_quat(m)), "half": _round((hi - lo) / 2)}


def _joint(p: dict, at: np.ndarray, d: np.ndarray, d_parent: np.ndarray) -> dict:
    j = p["joint"]
    name = p["name"]
    outward = X if name.endswith(".L") else -X if name.endswith(".R") else None
    f = _square(X, d)
    a = np.cross(d, f)

    def rng(key: str) -> tuple[float, float]:
        lo, hi = (float(x) for x in j.get(key, (0, 0)))
        if lo > 0 or hi < 0:
            raise RagdollError(f"{TABLE}: {name}: {key} {[lo, hi]} must include 0 (the rest pose)")
        return lo, hi

    def signed(key: str, s: float) -> tuple[float, float]:
        lo, hi = rng(key)
        if outward is None and lo != -hi:
            raise RagdollError(f"{TABLE}: {name}: {key} must be symmetric for a part in the middle")
        return tuple(sorted((s * lo, s * hi)))

    def sign_of(moved: np.ndarray) -> float:
        return 1.0 if outward is None or np.dot(moved, outward) >= 0 else -1.0

    def half(lo: float, hi: float) -> float:
        return math.radians(max((hi - lo) / 2, 1.0))

    out: dict = {"position": _round(at)}
    if "bend" in j:
        beta = math.degrees(math.acos(np.clip(np.dot(d, d_parent), -1, 1)))
        if beta < MIN_HINGE_REST:
            raise RagdollError(f"{TABLE}: {name}: bent only {beta:.1f} degrees in the rest pose, can't tell which way it bends")
        n = _unit(np.cross(d_parent, d))
        s = 1.0
        if np.dot(n, X) < 0:
            n, s = -n, -1.0
        b0, b1 = (float(x) for x in j["bend"])
        tw = sorted((s * (b0 - beta), s * (b1 - beta)))
        if not tw[0] <= 0 <= tw[1]:
            raise RagdollError(f"{TABLE}: {name}: bend {[b0, b1]} must include the rest pose's {beta:.0f} degrees")
        t_lo, t_hi = rng("twist")
        a_lo, a_hi = rng("abduct")
        out |= {
            "twist1": _round(n), "plane1": _round(d), "twist2": _round(n), "plane2": _round(d),
            "twistMin": round(math.radians(tw[0]), 5), "twistMax": round(math.radians(tw[1]), 5),
            "planeHalfCone": round(half(t_lo, t_hi), 5), "normalHalfCone": round(half(a_lo, a_hi), 5),
            "restBend": round(beta, 2),
            "axes": {"bend": _round(s * n)},
        }
        return out
    s_abd = sign_of(_rotate(d, a, 1) - d)
    front = _square(Z, d) if abs(np.dot(Z, d)) < 0.95 else f
    s_tw = sign_of(_rotate(front, d, 1) - front)
    f_lo, f_hi = rng("flex")
    a_lo, a_hi = signed("abduct", s_abd)
    t_lo, t_hi = signed("twist", s_tw)
    c_f, c_a = (f_lo + f_hi) / 2, (a_lo + a_hi) / 2
    h_f, h_a = max((f_hi - f_lo) / 2, 1.0), max((a_hi - a_lo) / 2, 1.0)
    if (c_f / h_f) ** 2 + (c_a / h_a) ** 2 > 1:
        raise RagdollError(f"{TABLE}: {name}: the rest pose is outside the swing cone (flex and abduct ranges too lopsided)")

    def centre(v: np.ndarray) -> np.ndarray:
        return _rotate(_rotate(v, f, c_f), a, c_a)

    out |= {
        "twist1": _round(centre(d)), "plane1": _round(centre(f)), "twist2": _round(d), "plane2": _round(f),
        "twistMin": round(math.radians(t_lo), 5), "twistMax": round(math.radians(t_hi), 5),
        "planeHalfCone": round(math.radians(h_f), 5), "normalHalfCone": round(math.radians(h_a), 5),
        "axes": {"flex": _round(f), "abduct": _round(s_abd * a), "twist": _round(s_tw * d)},
    }
    return out


def build_ragdoll(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray, bones: list[str],
                  rest_world: np.ndarray, mass: float, table: Path = TABLE) -> dict:
    parts, _ = load_table(table)
    index = {b: i for i, b in enumerate(bones)}
    owner = np.full(len(bones), -1)
    for pi, p in enumerate(parts):
        for b in p["bones"]:
            j = index.get(PREFIX + b)
            if j is None:
                raise RagdollError(f"{table}: {p['name']}: no bone {PREFIX + b} in this rig")
            if owner[j] >= 0:
                raise RagdollError(f"{table}: bone {b} is in both {parts[owner[j]]['name']} and {p['name']}")
            owner[j] = pi
    if (owner < 0).any():
        missing = [bones[j] for j in np.nonzero(owner < 0)[0]]
        raise RagdollError(f"{table}: bones in no part: {', '.join(missing)}")

    share = np.zeros((len(positions), len(parts)))
    for k in range(joints.shape[1]):
        np.add.at(share, (np.arange(len(positions)), owner[joints[:, k]]), weights[:, k])
    vpart = share.argmax(1)

    names = [p["name"] for p in parts]
    heads = [rest_world[index[PREFIX + p["bones"][0]]][:3, 3] for p in parts]
    children = {i: [c for c, q in enumerate(parts) if q.get("parent") == p["name"]] for i, p in enumerate(parts)}

    axes = []
    for i, p in enumerate(parts):
        lead = rest_world[index[PREFIX + p["bones"][0]]]
        if p["shape"] in ("capsule-across", "capsule-up"):
            axes.append(Y.copy())
        elif p["shape"] == "box":
            toe = [b for b in p["bones"] if b != p["bones"][0]]
            axes.append(_unit(rest_world[index[PREFIX + toe[0]]][:3, 3] - heads[i]) if toe else _unit(lead[:3, 1]))
        elif len(children[i]) == 1:
            axes.append(_unit(heads[children[i][0]] - heads[i]))
        else:
            axes.append(_unit(lead[:3, 1]))

    out_parts = []
    for i, p in enumerate(parts):
        v = positions[vpart == i]
        if len(v) < 20:
            raise RagdollError(f"{table}: {p['name']}: only {len(v)} vertices move with it")
        part = {
            "name": p["name"],
            "bones": [PREFIX + b for b in p["bones"]],
            "parent": names.index(p["parent"]) if "parent" in p else -1,
            "mass": round(float(p["mass"]) * mass, 4),
            "position": _round(heads[i]),
            "shape": _fit(p["shape"], v, heads[i], axes[i]),
        }
        if "parent" in p:
            pi = names.index(p["parent"])
            part["joint"] = _joint(p, heads[i], axes[i], axes[pi])
        out_parts.append(part)
    return {"version": 1, "mass": round(mass, 3), "parts": out_parts}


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
    data = np.ascontiguousarray(arr.transpose(0, 2, 1) if acc["type"] == "MAT4" else arr, dtype=dtype)
    stride = bv.get("byteStride")
    item_bytes = np.dtype(dtype).itemsize * ncomp
    if stride and stride != item_bytes:
        flat = data.reshape(len(data), ncomp)
        for i in range(len(flat)):
            blob[off + i * stride : off + i * stride + item_bytes] = flat[i].tobytes()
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
    s = re.sub(r"^mixamorig[:_.\-]?", "", name.strip(), flags=re.IGNORECASE)
    s = re.sub(r"\.\d+$", "", s)
    if s in known_bones:
        return PREFIX + s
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
    doc, blob = _read_glb(src_path)
    skins = doc.get("skins") or []
    if not skins:
        raise ValueError(f"{src_path}: no skin found (rig the character to Mixamo first)")
    skin = skins[0]
    joint_nodes: list[int] = list(skin["joints"])
    nodes = doc["nodes"]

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

    parts_table, _ = load_table()
    known_bones = {b for p in parts_table for b in p["bones"]}
    joint_names = [_normalize_mixamo_name(nodes[ni].get("name", f"bone_{ni}"), known_bones) for ni in joint_nodes]
    for ni, jname in zip(joint_nodes, joint_names):
        nodes[ni]["name"] = jname

    mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n and n.get("skin", -1) == 0]
    if not mesh_nodes:
        mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n]
    if not mesh_nodes:
        raise ValueError(f"{src_path}: no mesh nodes found")

    all_world_pos = []
    for mn in mesh_nodes:
        mw = world[mn]
        mesh = doc["meshes"][nodes[mn]["mesh"]]
        for prim in mesh["primitives"]:
            p = _read_accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
            all_world_pos.append((p @ mw[:3, :3].T) + mw[:3, 3])
    pts_all = np.vstack(all_world_pos)
    cur_height = float(pts_all[:, 1].max() - pts_all[:, 1].min())
    scale = (target_height / cur_height) if (target_height and cur_height > 1e-4) else 1.0

    a = np.deg2rad(yaw_deg)
    ca, sa = float(np.cos(a)), float(np.sin(a))
    R_yaw = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)

    hips_j = next((j for j, nm in enumerate(joint_names) if nm == PREFIX + "Hips"), 0)
    hips_w = world[joint_nodes[hips_j]][:3, 3]
    pts_rot = (pts_all * scale) @ R_yaw.T
    hips_rot = (hips_w * scale) @ R_yaw.T
    shift = np.array([-hips_rot[0], -float(pts_rot[:, 1].min()), -hips_rot[2]], dtype=np.float64)

    T_glob = np.eye(4, dtype=np.float64)
    T_glob[:3, :3] = R_yaw * scale
    T_glob[:3, 3] = shift

    baked_pos_list, baked_j_list, baked_w_list = [], [], []
    visited_pos_acc, visited_nrm_acc, visited_tgt_acc = set(), set(), set()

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
                        _write_accessor_inplace(doc, blob, ta, d @ M_mesh[:3, :3].T)
                    visited_tgt_acc.add(ta)
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                baked_pos_list.append(p_new)
                baked_j_list.append(_read_accessor(doc, blob, attrs["JOINTS_0"]).astype(np.int64))
                baked_w_list.append(_read_accessor(doc, blob, attrs["WEIGHTS_0"]).astype(np.float64))

    rest_world = np.zeros((len(joint_nodes), 4, 4), dtype=np.float64)
    for j, ni in enumerate(joint_nodes):
        t_j, q_j = mat_to_trs(T_glob @ world[ni])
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

    joint_set = set(joint_nodes)
    joint_to_idx = {ni: j for j, ni in enumerate(joint_nodes)}
    root_joints = [ni for ni in joint_nodes if parent_of[ni] not in joint_set]

    for j, ni in enumerate(joint_nodes):
        p = parent_of[ni]
        loc = np.linalg.inv(rest_world[joint_to_idx[p]]) @ rest_world[j] if p in joint_to_idx else rest_world[j]
        t_l, q_l = mat_to_trs(loc)
        nodes[ni].pop("matrix", None)
        nodes[ni].pop("scale", None)
        nodes[ni]["translation"] = t_l
        nodes[ni]["rotation"] = q_l

    for mn in mesh_nodes:
        for k in ("matrix", "translation", "rotation", "scale"):
            nodes[mn].pop(k, None)
    scene = doc["scenes"][doc.get("scene", 0)]
    scene["nodes"] = list(dict.fromkeys([*root_joints, *mesh_nodes]))
    if "skeleton" in skin:
        skin["skeleton"] = root_joints[0]
    if "inverseBindMatrices" in skin:
        _write_accessor_inplace(doc, blob, skin["inverseBindMatrices"], np.linalg.inv(rest_world))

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

    r_idx = {nm: i for i, nm in enumerate(rag_names)}
    for mid, parent_b, child_b, nudge_z in (
        ("LeftLeg", "LeftUpLeg", "LeftFoot", 0.03),
        ("RightLeg", "RightUpLeg", "RightFoot", 0.03),
        ("LeftForeArm", "LeftArm", "LeftHand", -0.04),
        ("RightForeArm", "RightArm", "RightHand", -0.04),
    ):
        if all((PREFIX + b) in r_idx for b in (mid, parent_b, child_b)):
            im, ip, ic = r_idx[PREFIX + mid], r_idx[PREFIX + parent_b], r_idx[PREFIX + child_b]
            if "ForeArm" in mid:
                # Level elbow Y onto the shoulder-wrist line in ragdoll-only axis detection so
                # the elbow hinge bends cleanly forward (about vertical) rather than downward.
                rag_world[im, 1, 3] = 0.5 * (rag_world[ip, 1, 3] + rag_world[ic, 1, 3])
                rag_world[im, 2, 3] = 0.5 * (rag_world[ip, 2, 3] + rag_world[ic, 2, 3]) + nudge_z
            else:
                v1 = rag_world[im, :3, 3] - rag_world[ip, :3, 3]
                v2 = rag_world[ic, :3, 3] - rag_world[im, :3, 3]
                cos_a = np.clip(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8), -1.0, 1.0)
                if np.degrees(np.arccos(cos_a)) < 6.0:
                    rag_world[im, 2, 3] += nudge_z

    ragdoll = build_ragdoll(all_pos, rag_j, all_w, rag_names, rag_world, mass_kg)
    doc.setdefault("asset", {}).setdefault("extras", {})["ragdoll"] = ragdoll
    doc["asset"]["extras"]["wrapped_from"] = str(src_path.name)

    size = _write_glb(doc, blob, out_path)
    return {
        "size_bytes": size,
        "vertices": len(all_pos),
        "bones": len(joint_nodes),
        "ragdoll_parts": len(ragdoll["parts"]),
        "height_m": round(float(all_pos[:, 1].max() - all_pos[:, 1].min()), 4),
        "mass_kg": mass_kg,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Normalise a Mixamo-rigged .glb and inject its Jolt ragdoll.")
    p.add_argument("input", help="source Mixamo-rigged .glb")
    p.add_argument("-o", "--out", required=True, help="output .glb path")
    p.add_argument("--height", type=float, default=1.72, help="target height in metres (default 1.72)")
    p.add_argument("--no-scale", action="store_true", help="keep source height unchanged")
    p.add_argument("--mass", type=float, default=75.0, help="ragdoll mass in kg (default 75)")
    p.add_argument("--yaw", type=float, default=0.0, help="yaw rotation in degrees (e.g. 180 if facing -z)")
    args = p.parse_args(argv)

    t = time.time()
    info = wrap_glb(
        Path(args.input),
        Path(args.out),
        target_height=None if args.no_scale else args.height,
        mass_kg=args.mass,
        yaw_deg=args.yaw,
    )
    print(
        f"{args.out} ({info['size_bytes'] / 1e6:.1f} MB, {info['vertices']} vertices, "
        f"{info['bones']} bones, {info['ragdoll_parts']} ragdoll parts, "
        f"height {info['height_m']} m, mass {info['mass_kg']} kg) in {time.time() - t:.1f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
