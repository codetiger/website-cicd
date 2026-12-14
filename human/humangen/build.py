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
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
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
    cloth: dict | None = None  # the garments' cloth proxies (drape.py)
    cloth_nodes: np.ndarray | None = None  # (V, 4) proxy nodes each vertex follows (garments only)
    cloth_weights: np.ndarray | None = None  # (V, 4)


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


def _mime_for(path: Path) -> str:
    return "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"


def _resolve_tex(person_path: Path, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (person_path.parent / p)


def _pack_roughness(raw_path: Path) -> tuple[bytes, str]:
    """Ensure roughness map is RGB with roughness in G and metallic=0 in B (glTF 2.0)."""
    img = Image.open(raw_path)
    if img.mode in ("RGB", "RGBA"):
        return raw_path.read_bytes(), _mime_for(raw_path)
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    rgb = np.stack([np.full_like(g, 255), g, np.zeros_like(g)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=True)
    return buf.getvalue(), "image/png"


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
    extra_hashes: list[str] = []
    if person.export.head_delta:
        dp = _resolve_tex(person.path, person.export.head_delta)
        raw_d = dp.read_bytes()
        extra_hashes.append(hashlib.sha256(raw_d).hexdigest()[:16])
        with np.load(io.BytesIO(raw_d)) as npz:
            d_idx = npz["indices"].astype(np.int64)
            d_val = npz["deltas"].astype(np.float64)
            v_rest[d_idx] += d_val
    faces = model.faces.cpu().numpy()
    uv_faces = model.face_texture_coordinate_indices.cpu().numpy()
    uv = model.texture_coordinates.cpu().numpy()

    # Split vertices on UV seams: one glTF vertex per (position, uv) pair.
    pairs = np.stack([faces.ravel(), uv_faces.ravel()], 1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    src, uv_src = uniq[:, 0], uniq[:, 1]
    tri = inverse.reshape(-1, 3).astype(np.uint32)

    normals = vertex_normals(v_rest, faces)[src]  # smooth across seams

    skin_mat: dict = {"color": srgb_to_linear(person.export.skin), "rough": 0.6, "metal": 0.0}
    tex_hashes: list[str] = []
    if person.export.skin_albedo:
        p = _resolve_tex(person.path, person.export.skin_albedo)
        raw_bytes = p.read_bytes()
        skin_mat["base_color_img"] = raw_bytes
        skin_mat["base_color_mime"] = _mime_for(p)
        tex_hashes.append(hashlib.sha256(raw_bytes).hexdigest()[:16])
    if person.export.skin_normal:
        p = _resolve_tex(person.path, person.export.skin_normal)
        raw_bytes = p.read_bytes()
        skin_mat["normal_img"] = raw_bytes
        skin_mat["normal_mime"] = _mime_for(p)
        skin_mat["normal_scale"] = 0.45
        tex_hashes.append(hashlib.sha256(raw_bytes).hexdigest()[:16])
    if person.export.skin_roughness:
        p = _resolve_tex(person.path, person.export.skin_roughness)
        raw_bytes, mime = _pack_roughness(p)
        skin_mat["roughness_img"] = raw_bytes
        skin_mat["roughness_mime"] = mime
        skin_mat["rough"] = 1.0  # glTF multiplies roughnessFactor * texture.g
        tex_hashes.append(hashlib.sha256(raw_bytes).hexdigest()[:16])

    materials = {
        "skin": skin_mat,
        "eye": {
            "color": (1.0, 1.0, 1.0),
            "rough": 0.06,
            "metal": 0.0,
            "base_color_img": _eye_texture_png(person.export.eyes),
            "base_color_mime": "image/png",
        },
        "cavity": {"color": srgb_to_linear("#2a1414"), "rough": 0.8, "metal": 0.0},
        "tongue": {"color": srgb_to_linear("#a85858"), "rough": 0.45, "metal": 0.0},
    }
    fmat = face_materials(model)
    primitives = {m: tri[fmat == m] for m in materials if (fmat == m).any()}
    colors = np.ones((len(src), 3))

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
    seed = [anny_version(), person.seed_text, *extra_hashes, *tex_hashes]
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
    if "eye" in primitives:
        _remap_eye_uvs(positions, primitives["eye"], uvs)
    j_out = joints[src]
    w_out = weights[src]
    ref_out = points(posed_vertices)[src]
    v_src = src

    cloth = cloth_nodes = cloth_weights = None
    if person.outfit.tshirt or person.outfit.pants:
        from .clothing import build_outfit

        garments = build_outfit(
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

        # The room simulates the garments as cloth (drape.py); skin they cover is culled
        from .drape import layer_garments, make_cloth

        garment_faces = {g.name: primitives[g.name].astype(np.int64) for g in garments}
        positions = layer_garments(positions, normals, primitives["skin"].astype(np.int64), garment_faces)
        ref_out = ref_out.copy()
        ref_out[len(ref_out) - sum(len(g.positions) for g in garments) :] = positions[len(positions) - sum(len(g.positions) for g in garments) :]
        cloth, cloth_nodes, cloth_weights, culled = make_cloth(
            positions, normals, j_out, w_out, len(model.bone_labels), primitives["skin"].astype(np.int64), garment_faces,
            list(model.bone_labels),
        )
        primitives["skin"] = primitives["skin"][~culled]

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
        cloth=cloth,
        cloth_nodes=cloth_nodes,
        cloth_weights=cloth_weights,
    )


def _remap_eye_uvs(positions: np.ndarray, eye_faces: np.ndarray, uvs: np.ndarray) -> None:
    """Project each eyeball's vertices onto a clean front-centered [0, 1]^2 UV disc for crisp iris texturing."""
    eye_v = np.unique(eye_faces)
    if len(eye_v) == 0:
        return
    for side in (eye_v[positions[eye_v, 0] > 0], eye_v[positions[eye_v, 0] <= 0]):
        if len(side) == 0:
            continue
        p = positions[side]
        # Center the UV disc on the front pole (+z) of the eyeball, shifted slightly down to the visible pupil center
        centre = 0.5 * (p.min(0) + p.max(0))
        d = p - centre
        rad = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        dn = d / rad
        # Offset slightly (-0.14 in y) so the iris centers naturally in the eyelid opening
        u = np.clip(0.5 + dn[:, 0] * 0.48, 0.01, 0.99)
        v = np.clip(0.5 - (dn[:, 1] + 0.14) * 0.48, 0.01, 0.99)
        uvs[side, 0] = u
        uvs[side, 1] = v


def _eye_texture_png(iris_hex: str, size: int = 256) -> bytes:
    """Generate a crisp procedural eyeball texture (sclera, limbal ring, fibrous iris, pupil) in sRGB PNG."""
    iris_srgb = np.array([int(iris_hex[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0
    # Rich deep iris tone with subtle radial brown fibers (not washed-out light brown)
    iris_mid = np.clip(iris_srgb * 1.12 + np.array([0.035, 0.018, 0.009], dtype=np.float32), 0.03, 0.70)
    iris_inner = np.clip(iris_mid * 1.30 + np.array([0.035, 0.018, 0.006], dtype=np.float32), 0.04, 0.78)
    limbal_col = np.clip(iris_srgb * 0.40, 0.012, 0.10)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx / (size - 1.0)) * 2.0 - 1.0  # -1..1
    ny = (yy / (size - 1.0)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)
    theta = np.arctan2(ny, nx)

    # Natural off-white sclera with gentle peripheral warm-pink tint & subtle upper-lid shadow
    sclera_base = np.array([0.90, 0.875, 0.85], dtype=np.float32)
    edge_pink = np.clip((r - 0.58) / 0.38, 0.0, 1.0)
    img = np.broadcast_to(sclera_base[None, None, :], (size, size, 3)).copy()
    img[..., 0] *= 1.0 - 0.03 * edge_pink
    img[..., 1] *= 1.0 - 0.11 * edge_pink
    img[..., 2] *= 1.0 - 0.13 * edge_pink
    # Soft upper-eyelid ambient occlusion across the top of the sclera
    top_ao = np.clip((-ny - 0.22) / 0.45, 0.0, 1.0) * 0.22
    img *= 1.0 - top_ao[..., None]

    # Full natural iris size (~0.63 in [-1, 1]) so top tucks under upper lid & bottom kisses lower lid
    r_iris = 0.63
    r_pupil = 0.27

    # Radial fibrous stroma pattern inside the iris
    fibers = (
        0.50
        + 0.22 * np.sin(theta * 36.0 + r * 8.0)
        + 0.16 * np.sin(theta * 64.0 - r * 14.0)
        + 0.12 * np.cos(theta * 19.0 + 1.3)
    )
    fibers = np.clip(fibers, 0.0, 1.0)
    # Inner collarette ring around pupil
    collarette = np.exp(-0.5 * ((r - (r_pupil + 0.065)) / 0.045) ** 2)
    iris_col = (
        iris_mid[None, None, :] * (0.72 + 0.52 * fibers[..., None])
        + (iris_inner - iris_mid)[None, None, :] * (0.65 * collarette[..., None])
    )
    # Dark limbal ring at outer edge of iris
    limbal = np.clip((r - (r_iris - 0.055)) / 0.050, 0.0, 1.0)
    iris_col = iris_col * (1.0 - 0.72 * limbal[..., None]) + limbal_col[None, None, :] * (0.72 * limbal[..., None])

    # Composite iris onto sclera with soft 1.5-px anti-aliased limbal edge
    iris_alpha = np.clip((r_iris - r) / 0.022, 0.0, 1.0)
    img = img * (1.0 - iris_alpha[..., None]) + np.clip(iris_col, 0.0, 1.0) * iris_alpha[..., None]

    # Crisp black pupil in center
    pupil_alpha = np.clip((r_pupil - r) / 0.016, 0.0, 1.0)
    pupil_col = np.array([0.018, 0.016, 0.018], dtype=np.float32)
    img = img * (1.0 - pupil_alpha[..., None]) + pupil_col[None, None, :] * pupil_alpha[..., None]

    buf = io.BytesIO()
    Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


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
