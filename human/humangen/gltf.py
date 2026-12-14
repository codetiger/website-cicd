"""A minimal binary glTF 2.0 (.glb) writer for one skinned, morphable mesh.

Layout: the skeleton's root node and the mesh node sit side by side under the
scene (a skinned mesh's own transform is ignored by most viewers, so it stays at
the identity). Bones are plain nodes with TRS, so they can be animated. Morph
targets are sparse accessors (only the vertices a facial action moves), named
in `mesh.extras.targetNames`, which three.js and Blender read.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .build import Rigged

FLOAT, UINT8, UINT16, UINT32 = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def mat_to_trs(m: np.ndarray) -> tuple[list[float], list[float]]:
    """Translation and quaternion (x, y, z, w) of a rigid 4x4 matrix."""
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt  # nearest rotation, in case of round-off
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
    x = np.copysign(x, r[2, 1] - r[1, 2])
    y = np.copysign(y, r[0, 2] - r[2, 0])
    z = np.copysign(z, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return [float(a) for a in m[:3, 3]], [float(a) for a in q / np.linalg.norm(q)]


class _Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def view(self, raw: bytes, target: int | None = None) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            v["target"] = target
        self.data += raw
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, a: np.ndarray, ctype: int, kind: str, target: int | None = None, bounds=False, normalized=False) -> int:
        dtype = {FLOAT: np.float32, UINT8: np.uint8, UINT16: np.uint16, UINT32: np.uint32}[ctype]
        a = np.ascontiguousarray(a, dtype=dtype)
        acc = {"bufferView": self.view(a.tobytes(), target), "componentType": ctype, "count": len(a), "type": kind}
        if normalized:
            acc["normalized"] = True
        if bounds:
            acc["min"] = [float(m) for m in a.reshape(len(a), -1).min(0)]
            acc["max"] = [float(m) for m in a.reshape(len(a), -1).max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def sparse_vec3(self, delta: np.ndarray, eps: float = 1e-7) -> int:
        """A VEC3 float accessor of len(delta) zeros with the non-zero rows stored sparsely."""
        d = delta.astype(np.float32)
        idx = np.nonzero(np.abs(d).max(1) > eps)[0].astype(np.uint32)
        acc = {"componentType": FLOAT, "count": len(d), "type": "VEC3",
               "min": [float(m) for m in np.minimum(d.min(0), 0)],
               "max": [float(m) for m in np.maximum(d.max(0), 0)]}
        if len(idx):
            acc["sparse"] = {
                "count": len(idx),
                "indices": {"bufferView": self.view(idx.tobytes()), "componentType": UINT32},
                "values": {"bufferView": self.view(np.ascontiguousarray(d[idx]).tobytes())},
            }
        self.accessors.append(acc)
        return len(self.accessors) - 1


def write_glb(r: Rigged, path: str | Path, name: str = "human") -> int:
    b = _Buffer()
    k = r.joints.shape[1]
    attrs = {
        "POSITION": b.accessor(r.positions, FLOAT, "VEC3", ARRAY_BUFFER, bounds=True),
        "NORMAL": b.accessor(r.normals, FLOAT, "VEC3", ARRAY_BUFFER),
        "TEXCOORD_0": b.accessor(r.uvs, FLOAT, "VEC2", ARRAY_BUFFER),
        "COLOR_0": b.accessor(r.colors, FLOAT, "VEC3", ARRAY_BUFFER),
    }
    for s in range(k // 4):
        attrs[f"JOINTS_{s}"] = b.accessor(r.joints[:, 4 * s : 4 * s + 4], UINT16, "VEC4", ARRAY_BUFFER)
        attrs[f"WEIGHTS_{s}"] = b.accessor(r.weights[:, 4 * s : 4 * s + 4], FLOAT, "VEC4", ARRAY_BUFFER)
    extras = r.extras
    if r.cloth is not None:
        # cloth proxies (drape.py): per vertex, the nodes it follows; the nodes as accessors
        # named in asset.extras.cloth
        attrs["_CLOTH_NODES"] = b.accessor(r.cloth_nodes, UINT16, "VEC4", ARRAY_BUFFER)
        w = np.round(np.asarray(r.cloth_weights) * 255)
        w[:, 0] += (255 - w.sum(1)) * (w.sum(1) > 0)  # still sums to 1 once normalised
        attrs["_CLOTH_WEIGHTS"] = b.accessor(w, UINT8, "VEC4", ARRAY_BUFFER, normalized=True)
        c = r.cloth
        extras = {**extras, "cloth": {
            "version": 1,
            "garments": c["garments"],
            "nodes": len(c["position"]),
            "position": b.accessor(c["position"], FLOAT, "VEC3"),
            "tri": b.accessor(c["tri"], UINT32, "VEC3"),
            "bary": b.accessor(c["bary"], FLOAT, "VEC3"),
            "offset": b.accessor(c["offset"], FLOAT, "VEC3"),
            "maxDistance": b.accessor(c["max_distance"], FLOAT, "SCALAR"),
            "pull": b.accessor(c["pull"], FLOAT, "SCALAR"),
            "backstop": b.accessor(c["backstop"], FLOAT, "SCALAR"),
            "skinning": b.accessor(c["skinning"], FLOAT, "SCALAR"),
            "joints": b.accessor(c["joints"], UINT16, "VEC4"),
            "weights": b.accessor(c["weights"], FLOAT, "VEC4"),
            "edges": b.accessor(c["edges"].ravel(), UINT32, "SCALAR"),
            "bends": b.accessor(c["bends"].ravel(), UINT32, "SCALAR"),
        }}
    targets = [{"POSITION": b.sparse_vec3(d)} for d in r.morphs]

    material_names = list(r.primitives)
    primitives = []
    for i, m in enumerate(material_names):
        p = {"attributes": attrs, "indices": b.accessor(r.primitives[m].ravel(), UINT32, "SCALAR", ELEMENT_ARRAY_BUFFER), "material": i, "mode": 4}
        if targets:
            p["targets"] = targets
        primitives.append(p)

    mesh = {"name": name, "primitives": primitives}
    if targets:
        mesh["weights"] = [float(w) for w in r.morph_weights]
        mesh["extras"] = {"targetNames": r.morph_names}

    nodes = []
    for j, bone in enumerate(r.bones):
        t, q = mat_to_trs(r.local[j])
        nodes.append({"name": bone, "translation": t, "rotation": q})
    for j, p in enumerate(r.parents):
        if p >= 0:
            nodes[p].setdefault("children", []).append(j)
    root = r.parents.index(-1)
    ibm = b.accessor(np.transpose(r.inverse_bind, (0, 2, 1)).reshape(-1, 16), FLOAT, "MAT4")  # column-major
    nodes.append({"name": name, "mesh": 0, "skin": 0})

    images: list[dict] = []
    textures: list[dict] = []

    def add_texture(raw: bytes, mime: str = "image/png") -> int:
        bv = b.view(raw)
        img_idx = len(images)
        images.append({"bufferView": bv, "mimeType": mime})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    materials = []
    for m in material_names:
        md = r.materials[m]
        pbr: dict = {
            "baseColorFactor": [*md["color"], 1.0],
            "metallicFactor": md["metal"],
            "roughnessFactor": md["rough"],
        }
        if md.get("base_color_img"):
            pbr["baseColorTexture"] = {"index": add_texture(md["base_color_img"], md.get("base_color_mime", "image/png"))}
        if md.get("roughness_img"):
            pbr["metallicRoughnessTexture"] = {"index": add_texture(md["roughness_img"], md.get("roughness_mime", "image/png"))}
        mat: dict = {"name": m, "pbrMetallicRoughness": pbr}
        if md.get("normal_img"):
            mat["normalTexture"] = {
                "index": add_texture(md["normal_img"], md.get("normal_mime", "image/png")),
                "scale": float(md.get("normal_scale", 1.0)),
            }
        if md.get("double_sided"):
            mat["doubleSided"] = True
        materials.append(mat)

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "humangen", "extras": extras},
        "scene": 0,
        "scenes": [{"name": name, "nodes": [root, len(nodes) - 1]}],
        "nodes": nodes,
        "meshes": [mesh],
        "skins": [{"name": "skeleton", "joints": list(range(len(r.bones))), "skeleton": root, "inverseBindMatrices": ibm}],
        "materials": materials,
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": len(b.data)}],
    }
    if textures:
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        gltf["images"] = images
        gltf["textures"] = textures

    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ = bytes(b.data) + b"\0" * (-len(b.data) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    out = struct.pack("<4sII", b"glTF", 2, total)
    out += struct.pack("<I4s", len(js), b"JSON") + js
    out += struct.pack("<I4s", len(bin_), b"BIN\0") + bin_
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(out)
    return total


def skin(r: Rigged) -> np.ndarray:
    """Linear blend skinning of the exported data, as a glTF viewer does it (morphs at their weights)."""
    v = r.positions + np.tensordot(np.asarray(r.morph_weights), r.morphs, 1) if len(r.morphs) else r.positions
    m = r.world @ r.inverse_bind  # (J, 4, 4)
    vh = np.concatenate([v, np.ones((len(v), 1))], 1)
    per = np.einsum("vkij,vj->vki", m[r.joints], vh)[..., :3]  # (V, k, 3)
    return (per * r.weights[..., None]).sum(1)
