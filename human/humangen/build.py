"""Person -> a rigged mesh in glTF conventions (Y up, metres, facing +z, feet on y = 0).

Anny works Z up, facing -y, centred on the body. One rotation (x, y, z) -> (x, z, -y)
and a shift put the soles on y = 0 and the root bone over the origin: the room's
"origin at the bottom centre" convention.

The mesh is the rest shape (bind pose). The skeleton's nodes carry the posed bone
transforms, so a viewer skinning it with the exported weights draws the pose, and
can re-pose it. Facial actions become morph targets (rest-space deltas, as Anny
applies them before skinning) unless `export.expressions: bake`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import torch

from .config import Person
from .model import anny_version, load_model
from .space import ParamSpace

# Anny -> glTF axes: (x, y, z) -> (x, z, -y)
AXES = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)

# Body-part segmentation labels (Anny's UV mask) -> material
PART_MATERIALS = {
    "eye_front.L": "eye", "eye_front.R": "eye",
    "eye_back.L": "cavity", "eye_back.R": "cavity",
    "eye_cavity.L": "cavity", "eye_cavity.R": "cavity",
    "mouth_cavity": "cavity", "tongue": "tongue",
}

# Bone-head distances reported as measurements (anny / makehuman rigs, then mixamo)
SEGMENTS = {
    "upperarm.L": [("upperarm01.L", "lowerarm01.L"), ("mixamorig:LeftArm", "mixamorig:LeftForeArm")],
    "lowerarm.L": [("lowerarm01.L", "wrist.L"), ("mixamorig:LeftForeArm", "mixamorig:LeftHand")],
    "upperleg.L": [("upperleg01.L", "lowerleg01.L"), ("mixamorig:LeftUpLeg", "mixamorig:LeftLeg")],
    "lowerleg.L": [("lowerleg01.L", "foot.L"), ("mixamorig:LeftLeg", "mixamorig:LeftFoot")],
    "shoulders": [("upperarm01.L", "upperarm01.R"), ("mixamorig:LeftArm", "mixamorig:RightArm")],
    "hips": [("upperleg01.L", "upperleg01.R"), ("mixamorig:LeftUpLeg", "mixamorig:RightUpLeg")],
}


@dataclasses.dataclass
class Rigged:
    """Everything the glTF writer needs, already in glTF space (float64 until written)."""

    positions: np.ndarray  # (V, 3) rest pose
    normals: np.ndarray  # (V, 3)
    uvs: np.ndarray  # (V, 2), glTF orientation (v down)
    colors: np.ndarray  # (V, 3) linear, multiplies the material colour (irises)
    primitives: dict[str, np.ndarray]  # material -> (K, 3) indices
    materials: dict[str, dict]  # material -> {color: (r, g, b) linear, rough, metal}
    joints: np.ndarray  # (V, k) bone indices
    weights: np.ndarray  # (V, k), rows sum to 1
    bones: list[str]
    parents: list[int]  # -1 for the root
    local: np.ndarray  # (J, 4, 4) posed transform of each bone relative to its parent
    world: np.ndarray  # (J, 4, 4) posed world transforms
    inverse_bind: np.ndarray  # (J, 4, 4) inverse of the rest world transforms
    morph_names: list[str]
    morphs: np.ndarray  # (M, V, 3) position deltas
    morph_weights: list[float]
    vertex_source: np.ndarray  # (V,) Anny vertex each glTF vertex comes from
    reference: np.ndarray  # (V, 3) Anny's own posed vertices, for checking the skinning
    extras: dict


def srgb_to_linear(hex_color: str) -> tuple[float, float, float]:
    c = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(a) for a in lin)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area-weighted
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def face_materials(model) -> np.ndarray:
    from anny.face_segmentation import get_face_segmentation_mask

    mat = np.full(len(model.faces), "skin", dtype=object)
    for part, name in PART_MATERIALS.items():
        mat[get_face_segmentation_mask(model, [part]).cpu().numpy()] = name
    return mat


def build(person: Person) -> Rigged:
    model = load_model(person.rig)
    space = ParamSpace(model)
    x = space.vector(person.values)
    ex = space.mask("expression")
    morphs = person.export.expressions == "morphs"
    n_ex = int(ex.sum())

    # Batch: [0] the person (expressions out if they become morphs), [1..] one per facial action.
    base = x.clone()
    if morphs:
        base[ex] = 0
    batch = base.repeat(1 + (n_ex if morphs else 0), 1)
    if morphs:
        batch[1:, ex] = torch.eye(n_ex, dtype=batch.dtype)
    with torch.no_grad():
        out = space.forward(batch)
    rest = out["rest_vertices"].numpy()  # (B, N, 3)
    heads = out["rest_bone_heads"][0].numpy()
    rest_bones = out["rest_bone_poses"][0].numpy()
    posed_bones = out["bone_poses"][0].numpy()
    posed_vertices = out["vertices"][0].numpy()

    # glTF frame: rotate, soles on y = 0, root bone over the origin
    shift = -(rest[0] @ AXES.T).min(0) * [0, 1, 0]
    root = AXES @ heads[0]
    shift[[0, 2]] = -root[[0, 2]]
    C = np.eye(4)
    C[:3, :3] = AXES
    C[:3, 3] = shift

    def points(p):
        return p @ AXES.T + shift

    v_rest = points(rest[0])
    faces = model.faces.cpu().numpy()
    uv_faces = model.face_texture_coordinate_indices.cpu().numpy()
    uv = model.texture_coordinates.cpu().numpy()

    # Split vertices on UV seams: one glTF vertex per (position, uv) pair.
    pairs = np.stack([faces.ravel(), uv_faces.ravel()], 1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    src, uv_src = uniq[:, 0], uniq[:, 1]
    tri = inverse.reshape(-1, 3).astype(np.uint32)

    normals = vertex_normals(v_rest, faces)[src]  # smooth across seams

    materials = {
        "skin": {"color": srgb_to_linear(person.export.skin), "rough": 0.6, "metal": 0.0},
        "eye": {"color": srgb_to_linear("#eeeae4"), "rough": 0.08, "metal": 0.0},
        "cavity": {"color": srgb_to_linear("#2a1414"), "rough": 0.8, "metal": 0.0},
        "tongue": {"color": srgb_to_linear("#a85858"), "rough": 0.45, "metal": 0.0},
    }
    fmat = face_materials(model)
    primitives = {m: tri[fmat == m] for m in materials if (fmat == m).any()}
    colors = np.ones((len(src), 3))
    colors[_iris(v_rest, faces, fmat, model)[src]] = srgb_to_linear(person.export.eyes)
    pupil = _iris(v_rest, faces, fmat, model, degrees=9)[src]
    colors[pupil] = 0.004

    # Skin weights: the k strongest of Anny's 9 influences, renormalised.
    k = person.export.influences
    w_all = model.vertex_bone_weights.cpu().numpy()
    i_all = model.vertex_bone_indices.cpu().numpy()
    order = np.argsort(-w_all, axis=1)[:, :k]
    weights = np.take_along_axis(w_all, order, 1)
    joints = np.take_along_axis(i_all, order, 1)
    weights /= weights.sum(1, keepdims=True)
    joints[weights == 0] = 0
    dropped = float((1 - np.take_along_axis(w_all, order, 1).sum(1)).max())

    parents = [int(p) for p in model.bone_parents]
    world = C @ posed_bones
    rest_world = C @ rest_bones
    local = np.stack([world[j] if p < 0 else np.linalg.inv(world[p]) @ world[j] for j, p in enumerate(parents)])

    if morphs:
        deltas = ((rest[1:] - rest[0]) @ AXES.T)[:, src]
        names = space.names("expression")
        mw = [float(person.values.get("expression", {}).get(n, 0.0)) for n in names]
    else:
        deltas, names, mw = np.zeros((0, len(src), 3)), [], []

    report = measurements(model, out["rest_vertices"][0], heads, person.rig)
    report["skin_weight_dropped_max"] = round(dropped, 4)
    seed = [anny_version(), person.seed_text]
    ragdoll = None
    if person.export.ragdoll:
        from .ragdoll import build_ragdoll, load_table

        ragdoll = build_ragdoll(v_rest[src], joints[src], weights[src], list(model.bone_labels), rest_world, report["mass_kg"])
        seed.append(load_table()[1])
    extras = {
        "generator": "humangen (website-cicd/human)",
        "model": f"anny {anny_version()}, rig {person.rig}",
        "licence": "mesh and targets: MakeHuman/MPFB2, CC0 1.0; model: Anny, Apache-2.0",
        "source": str(person.path),
        "hash": hashlib.sha256(json.dumps(seed).encode()).hexdigest()[:16],
        "params": person.values,
        "measurements": report,
    }
    if ragdoll:
        extras["ragdoll"] = ragdoll

    positions = v_rest[src]
    uvs = np.stack([uv[uv_src, 0], 1 - uv[uv_src, 1]], 1)
    j_out = joints[src]
    w_out = weights[src]
    ref_out = points(posed_vertices)[src]
    v_src = src

    if person.outfit.tshirt or person.outfit.pants:
        from .clothing import build_outfit

        garments, culled = build_outfit(
            v_rest,
            w_all,
            i_all,
            len(model.bone_labels),
            model.base_mesh_vertex_indices.cpu().numpy(),
            k,
            tshirt_color=person.outfit.tshirt,
            pants_color=person.outfit.pants,
        )
        extras["licence"] += "; clothes: fitted from assets/clothes/t-shirt-jeans"
        # Cull covered interior skin triangles so body skin never pokes through garments
        if "skin" in primitives and culled.any():
            skin_tri = primitives["skin"]
            keep = ~culled[src[skin_tri]].all(axis=1)
            primitives["skin"] = skin_tri[keep]

        # Append each garment's vertices, skin weights, and primitive indices
        for g in garments:
            base_idx = len(positions)
            positions = np.vstack([positions, g.positions])
            normals = np.vstack([normals, g.normals])
            uvs = np.vstack([uvs, g.uvs])
            colors = np.vstack([colors, g.colors])
            j_out = np.vstack([j_out, g.joints])
            w_out = np.vstack([w_out, g.weights])
            primitives[g.name] = g.faces + np.uint32(base_idx)
            materials[g.name] = g.material
            if len(deltas):
                deltas = np.concatenate([deltas, np.zeros((len(deltas), len(g.positions), 3), dtype=deltas.dtype)], axis=1)
            v_src = np.concatenate([v_src, np.full(len(g.positions), -1, dtype=v_src.dtype)])
            ref_out = np.vstack([ref_out, g.positions])

    return Rigged(
        positions=positions,
        normals=normals,
        uvs=uvs,
        colors=colors,
        primitives=primitives,
        materials={m: materials[m] for m in primitives},
        joints=j_out,
        weights=w_out,
        bones=list(model.bone_labels),
        parents=parents,
        local=local,
        world=world,
        inverse_bind=np.linalg.inv(rest_world),
        morph_names=names,
        morphs=deltas,
        morph_weights=mw,
        vertex_source=v_src,
        reference=ref_out,
        extras=extras,
    )


def _iris(v: np.ndarray, faces: np.ndarray, fmat: np.ndarray, model, degrees: float = 24) -> np.ndarray:
    """Vertices of each eyeball within `degrees` of its front pole (Anny's -y, glTF +z)."""
    mask = np.zeros(len(v), dtype=bool)
    eye_v = np.unique(faces[fmat == "eye"])
    if len(eye_v) == 0:
        return mask
    for side in (eye_v[v[eye_v, 0] > 0], eye_v[v[eye_v, 0] <= 0]):
        if len(side) == 0:
            continue
        p = v[side]
        centre = (p.min(0) + p.max(0)) / 2
        d = p - centre
        cos = d[:, 2] / np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        mask[side[cos > np.cos(np.radians(degrees))]] = True
    return mask


def measurements(model, rest_vertices: torch.Tensor, heads: np.ndarray, rig: str) -> dict:
    from anny.anthropometry import Anthropometry

    a = Anthropometry(model)(rest_vertices[None])
    out = {
        "height_m": round(float(a["height"][0]), 4),
        "waist_m": round(float(a["waist_circumference"][0]), 4),
        "volume_l": round(float(a["volume"][0]) * 1000, 2),
        "mass_kg": round(float(a["mass"][0]), 1),
        "bmi": round(float(a["bmi"][0]), 1),
    }
    idx = {b: i for i, b in enumerate(model.bone_labels)}
    for name, pairs in SEGMENTS.items():
        for a_, b_ in pairs:
            if a_ in idx and b_ in idx:
                out[f"{name}_m"] = round(float(np.linalg.norm(heads[idx[a_]] - heads[idx[b_]])), 4)
    return out
