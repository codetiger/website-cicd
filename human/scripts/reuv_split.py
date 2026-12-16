"""Split harishankar.glb into separate PBR materials with standard continuous UVs.

Preserves the exact 3D mesh, 65-bone Mixamo rig, skin weights, and visual appearance:
1. Welds Meshy's UV-seam vertex splits while preserving per-loop original UVs and weights.
2. Segments faces into 6 clean materials: skin, hair, eye, tshirt, pants, shoes.
3. Marks exact 1-edge-wide anatomical/garment seams per material and unwraps continuous
   standard UVs into each material's own [0, 1]^2 UV space.
4. Bakes the original albedo texture from UVMap -> CleanUV using Cycles EMIT (1:1 color
   transfer with zero lighting distortion) into 6 separate texture maps.
5. Assigns clean per-material Principled BSDF PBR parameters and exports a clean GLB.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python \
        human/scripts/reuv_split.py -- \
        --in human/harishankar/harishankar_mixamo.glb \
        --out /tmp/harishankar_clean.glb \
        --tex-dir human/harishankar/textures
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import deque

import bmesh
import bpy
import numpy as np
from mathutils import Vector


MAT_SPECS = {
    "skin":   {"res": 1024, "roughness": 0.55, "metallic": 0.0},
    "hair":   {"res": 512,  "roughness": 0.48, "metallic": 0.0},
    "eye":    {"res": 512,  "roughness": 0.18, "metallic": 0.0},
    "tshirt": {"res": 1024, "roughness": 0.85, "metallic": 0.0},
    "pants":  {"res": 1024, "roughness": 0.88, "metallic": 0.0},
    "shoes":  {"res": 512,  "roughness": 0.52, "metallic": 0.0},
}
MAT_ORDER = ["skin", "hair", "eye", "tshirt", "pants", "shoes"]


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--tex-dir", required=True)
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def find_mesh_and_armature():
    mesh_obj = None
    arm_obj = None
    for o in bpy.data.objects:
        if o.type == "MESH" and mesh_obj is None:
            mesh_obj = o
        elif o.type == "ARMATURE" and arm_obj is None:
            arm_obj = o
    if mesh_obj is None:
        raise RuntimeError("No mesh object found in imported GLB")
    return mesh_obj, arm_obj


def sample_image_rgb(img: bpy.types.Image, uvs: np.ndarray) -> np.ndarray:
    """Sample RGB [0..255] from a Blender Image at normalized (u, v) coordinates."""
    w, h = img.size[0], img.size[1]
    pix = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(pix)
    arr = pix.reshape(h, w, 4)[:, :, :3] * 255.0
    px = np.clip((uvs[:, 0] * (w - 1)).astype(np.int32), 0, w - 1)
    py = np.clip((uvs[:, 1] * (h - 1)).astype(np.int32), 0, h - 1)
    return arr[py, px]


def build_face_adjacency(bm: bmesh.types.BMesh) -> list[list[int]]:
    adj = [[] for _ in range(len(bm.faces))]
    for e in bm.edges:
        lf = e.link_faces
        if len(lf) == 2:
            a, b = lf[0].index, lf[1].index
            adj[a].append(b)
            adj[b].append(a)
    return adj


def connected_components(mask: np.ndarray, adj: list[list[int]]) -> list[list[int]]:
    visited = np.zeros(len(mask), dtype=bool)
    comps = []
    for i in np.flatnonzero(mask):
        if visited[i]:
            continue
        q = deque([int(i)])
        visited[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if mask[v] and not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def segment_faces(mesh_obj: bpy.types.Object, src_img: bpy.types.Image) -> np.ndarray:
    """Return per-face material index into MAT_ORDER using world-space Y-up coords + albedo."""
    me = mesh_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active

    n_faces = len(bm.faces)
    mw = mesh_obj.matrix_world

    # Blender (X, Y, Z) -> glTF Y-up (X, Z, -Y)
    fpos_gltf = np.zeros((n_faces, 3), dtype=np.float64)
    fuv = np.zeros((n_faces, 2), dtype=np.float64)
    for fi, f in enumerate(bm.faces):
        c = mw @ f.calc_center_median()
        fpos_gltf[fi] = (c.x, c.z, -c.y)
        u = sum(l[uv_layer].uv.x for l in f.loops) / len(f.loops)
        v = sum(l[uv_layer].uv.y for l in f.loops) / len(f.loops)
        fuv[fi] = (u, v)

    rgb = sample_image_rgb(src_img, fuv)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    gb_ratio = (g - b) / np.maximum(r, 1.0)
    b_ratio = b / np.maximum(r, 1.0)

    x, y, z = fpos_gltf[:, 0], fpos_gltf[:, 1], fpos_gltf[:, 2]
    adj = build_face_adjacency(bm)

    labels = np.zeros(n_faces, dtype=np.int32)
    idx_of = {name: i for i, name in enumerate(MAT_ORDER)}

    # 1. SHOES: bright/white faces below y < 0.115 + all sole faces below y < 0.045
    shoe_cand = ((y < 0.115) & (lum > 115)) | (y < 0.045)
    for comp in connected_components(shoe_cand, adj):
        if len(comp) >= 80:
            labels[comp] = idx_of["shoes"]

    # 2. TSHIRT first (before pants so orange hem never bleeds into pants):
    # warm orange/ochre torso + short sleeves (0.70 < y < 1.375, |x| < 0.385)
    shirt_cand = (
        (labels == 0)
        & (y > 0.70)
        & (y < 1.375)
        & (np.abs(x) < 0.385)
        & (r > 70)
        & (gb_ratio > 0.195)
        & (b_ratio < 0.38)
    )
    shirt_comps = connected_components(shirt_cand, adj)
    if shirt_comps:
        labels[shirt_comps[0]] = idx_of["tshirt"]

    # 3. PANTS: dark jeans between shoes and shirt hem (y < 0.78, not shoe/tshirt)
    pants_cand = (labels == 0) & (y < 0.78) & (lum < 115)
    pants_comps = connected_components(pants_cand, adj)
    if pants_comps:
        labels[pants_comps[0]] = idx_of["pants"]
        for comp in pants_comps[1:]:
            if len(comp) >= 30 and fpos_gltf[comp, 1].mean() < 0.75:
                labels[comp] = idx_of["pants"]

    # 4. HAIR: largest connected component of dark faces on head (y > 1.38)
    # Excludes eyebrows & facial stubble automatically!
    hair_cand = (labels == 0) & (y > 1.38) & (lum < 88)
    hair_comps = connected_components(hair_cand, adj)
    if hair_comps:
        labels[hair_comps[0]] = idx_of["hair"]

    # 5. EYE: left and right eyeballs (sclera seeds + adjacent pupil/iris inside tight eye socket)
    eye_box = (y > 1.502) & (y < 1.529) & (z > 0.116) & (np.abs(x) > 0.028) & (np.abs(x) < 0.078)
    sclera_seeds = eye_box & (rgb.min(axis=1) > 125) & ((r - b) < 60)
    is_skin_tone = (r > 105) & ((r - b) > 35) & (lum > 75)
    eye_mask = sclera_seeds.copy()
    q = deque(int(i) for i in np.flatnonzero(sclera_seeds))
    while q:
        u = q.popleft()
        for v in adj[u]:
            if not eye_mask[v] and eye_box[v] and not is_skin_tone[v]:
                eye_mask[v] = True
                q.append(v)
    labels[eye_mask] = idx_of["eye"]

    # 6. Clean up stray isolated 1-3 face specks via majority smoothing
    for _ in range(3):
        new_labels = labels.copy()
        for fi in range(n_faces):
            if labels[fi] == idx_of["eye"]:
                continue
            nbrs = [labels[v] for v in adj[fi] if labels[v] != idx_of["eye"]]
            if len(nbrs) >= 2 and all(nl != labels[fi] for nl in nbrs) and len(set(nbrs)) == 1:
                new_labels[fi] = nbrs[0]
        labels = new_labels

    # Fill any tiny enclosed holes (< 25 faces) inside tshirt, pants, hair, shoes, skin
    for target_name in ("tshirt", "pants", "hair", "shoes", "skin"):
        tid = idx_of[target_name]
        not_target = (labels != tid) & (labels != idx_of["eye"])
        for comp in connected_components(not_target, adj):
            if len(comp) < 25:
                border = set()
                for u in comp:
                    for v in adj[u]:
                        if labels[v] != labels[u]:
                            border.add(labels[v])
                if border == {tid}:
                    labels[comp] = tid

    bm.free()

    counts = {name: int((labels == idx_of[name]).sum()) for name in MAT_ORDER}
    print("[reuv] Face segmentation counts:", counts)
    return labels


def smooth_binary_partition(side: dict[int, int], mat_faces: list[bmesh.types.BMFace], mat_idx: int, passes: int = 2):
    """Smooth a binary face partition (0/1) so the boundary edge loop is clean and non-jagged."""
    for _ in range(passes):
        updates = {}
        for f in mat_faces:
            fi = f.index
            if fi not in side:
                continue
            nbr_vals = []
            for e in f.edges:
                for lf in e.link_faces:
                    if lf.index != fi and lf.material_index == mat_idx and lf.index in side:
                        nbr_vals.append(side[lf.index])
            if len(nbr_vals) >= 2:
                s = sum(nbr_vals)
                if s == 0 and side[fi] == 1:
                    updates[fi] = 0
                elif s == len(nbr_vals) and side[fi] == 0:
                    updates[fi] = 1
        side.update(updates)


def mark_partition_seams(
    bm: bmesh.types.BMesh,
    mat_idx: int,
    side: dict[int, int],
    edge_filter=None,
) -> int:
    """Mark an exact 1-edge-wide continuous seam along the boundary between side==0 and side==1."""
    count = 0
    for e in bm.edges:
        if len(e.link_faces) != 2:
            continue
        f0, f1 = e.link_faces[0], e.link_faces[1]
        if f0.material_index != mat_idx or f1.material_index != mat_idx:
            continue
        s0 = side.get(f0.index)
        s1 = side.get(f1.index)
        if s0 is not None and s1 is not None and s0 != s1:
            if edge_filter is None or edge_filter(e):
                e.seam = True
                count += 1
    return count


def mark_seams_for_material(
    bm: bmesh.types.BMesh,
    mat_name: str,
    mat_idx: int,
    mw,
):
    """Mark clean, exact 1-edge-wide standard anatomical/garment seams for `mat_idx`."""
    for e in bm.edges:
        e.seam = False

    def gltf_pos(v_or_vec):
        p = mw @ (v_or_vec.co if hasattr(v_or_vec, "co") else v_or_vec)
        return Vector((p.x, p.z, -p.y))

    def gltf_nrm(f):
        n = (mw.to_3x3() @ f.normal).normalized()
        return Vector((n.x, n.z, -n.y))

    mat_faces = [f for f in bm.faces if f.material_index == mat_idx]
    fcenter = {f.index: gltf_pos(f.calc_center_median()) for f in mat_faces}

    if mat_name == "skin":
        # 1. Head + neck (|x| < 0.25): single clean 1-edge-wide seam up the back midline (x=0, z < -0.01)
        head_side = {
            f.index: (1 if fcenter[f.index].x >= 0.0 else 0)
            for f in mat_faces
            if abs(fcenter[f.index].x) < 0.25 and fcenter[f.index].z < -0.01
        }
        smooth_binary_partition(head_side, mat_faces, mat_idx, passes=2)
        n_head = mark_partition_seams(bm, mat_idx, head_side)

        # 2. Left & right forearms + hands (|x| >= 0.25): top/dorsal vs bottom/palmar seam
        # Compute local arm centerline Y per X bin so the seam follows the arm & finger silhouette cleanly
        arm_faces = [f for f in mat_faces if abs(fcenter[f.index].x) >= 0.25]
        arm_side = {}
        for f in arm_faces:
            c = fcenter[f.index]
            # Arm centerline sits around y = 1.192 (slightly sloping from 1.20 at elbow to 1.192 at fingers)
            arm_side[f.index] = 1 if c.y >= 1.192 else 0
        smooth_binary_partition(arm_side, mat_faces, mat_idx, passes=2)
        n_arm = mark_partition_seams(bm, mat_idx, arm_side)
        print(f"[reuv] Seams for skin: head_back={n_head}, arms_dorsal_palmar={n_arm}")

    elif mat_name == "tshirt":
        # Classic 2-panel T-shirt pattern: Front panel (z >= z_mid) vs Back panel (z < z_mid)
        # Cleanly splits along side seams, shoulder seams, and sleeve top/bottom edges!
        z_mid = -0.015
        side = {f.index: (1 if fcenter[f.index].z >= z_mid else 0) for f in mat_faces}
        smooth_binary_partition(side, mat_faces, mat_idx, passes=3)
        n_seams = mark_partition_seams(bm, mat_idx, side)
        print(f"[reuv] Seams for tshirt: front_back={n_seams}")

    elif mat_name == "pants":
        # Classic 2-panel trouser pattern: Front of jeans vs Back of jeans!
        # Cleanly splits along outer seams, inner seams, and crotch rise!
        z_mid = -0.012
        side = {f.index: (1 if fcenter[f.index].z >= z_mid else 0) for f in mat_faces}
        smooth_binary_partition(side, mat_faces, mat_idx, passes=3)
        n_seams = mark_partition_seams(bm, mat_idx, side)
        print(f"[reuv] Seams for pants: front_back={n_seams}")

    elif mat_name == "hair":
        # Open hair cap shell: unwraps as ONE single continuous pelt island!
        print("[reuv] Seams for hair: 0 (single continuous hair cap pelt)")

    elif mat_name == "shoes":
        # Classic sneaker pattern:
        # 1. Sole rim (bottom sole ny < -0.55 vs upper) -> exact 1-edge-wide perimeter loop
        sole_side = {f.index: (1 if gltf_nrm(f).y < -0.55 else 0) for f in mat_faces}
        smooth_binary_partition(sole_side, mat_faces, mat_idx, passes=2)
        n_sole = mark_partition_seams(bm, mat_idx, sole_side)

        # 2. Back heel vertical slit on upper (z < -0.04, left/right of each shoe's center X)
        heel_side = {}
        for f in mat_faces:
            if sole_side[f.index] == 1:
                continue
            c = fcenter[f.index]
            if c.z < -0.04:
                shoe_cx = 0.125 if c.x >= 0 else -0.125
                heel_side[f.index] = 1 if c.x >= shoe_cx else 0
        smooth_binary_partition(heel_side, mat_faces, mat_idx, passes=1)
        n_heel = mark_partition_seams(bm, mat_idx, heel_side)
        print(f"[reuv] Seams for shoes: sole_rim={n_sole}, heel_slit={n_heel}")


def unwrap_eye_planar(bm: bmesh.types.BMesh, uv_layer, mat_idx: int, mw):
    """Unwrap Left and Right eyes cleanly side-by-side filling [0.05..0.95] of [0,1]^2."""
    left_loops = []
    right_loops = []
    for f in bm.faces:
        if f.material_index != mat_idx:
            continue
        c = mw @ f.calc_center_median()
        if c.x >= 0:
            left_loops.extend(f.loops)
        else:
            right_loops.extend(f.loops)

    for loops, (u0, u1) in [(right_loops, (0.05, 0.46)), (left_loops, (0.54, 0.95))]:
        if not loops:
            continue
        pts = np.array([
            ((mw @ l.vert.co).x, (mw @ l.vert.co).z) for l in loops
        ], dtype=np.float64)
        xmin, ymin = pts.min(axis=0)
        xmax, ymax = pts.max(axis=0)
        span = max(xmax - xmin, ymax - ymin, 1e-5)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        du = u1 - u0
        for l, (px, py) in zip(loops, pts):
            u = u0 + 0.5 * du + ((px - cx) / span) * du
            v = 0.5 + ((py - cy) / span) * du
            l[uv_layer].uv = (float(u), float(v))


def normalize_material_uvs(bm: bmesh.types.BMesh, uv_layer, mat_idx: int, pad: float = 0.03):
    """Uniformly scale+shift ONLY `mat_idx`'s UVs so they fill [pad, 1-pad]^2 cleanly."""
    loops = [l for f in bm.faces if f.material_index == mat_idx for l in f.loops]
    if not loops:
        return
    us = [l[uv_layer].uv.x for l in loops]
    vs = [l[uv_layer].uv.y for l in loops]
    umin, umax = min(us), max(us)
    vmin, vmax = min(vs), max(vs)
    span = max(umax - umin, vmax - vmin, 1e-6)
    target = 1.0 - 2.0 * pad
    scale = target / span
    du = (umax - umin) * scale
    dv = (vmax - vmin) * scale
    u_off = 0.5 * (1.0 - du)
    v_off = 0.5 * (1.0 - dv)
    for l in loops:
        u = (l[uv_layer].uv.x - umin) * scale + u_off
        v = (l[uv_layer].uv.y - vmin) * scale + v_off
        l[uv_layer].uv = (float(u), float(v))


def unwrap_all_materials(mesh_obj: bpy.types.Object):
    """Create `CleanUV` layer and unwrap each material independently into its own [0, 1]^2."""
    me = mesh_obj.data
    if "CleanUV" not in me.uv_layers:
        me.uv_layers.new(name="CleanUV")
    me.uv_layers.active = me.uv_layers["CleanUV"]

    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="EDIT")
    mw = mesh_obj.matrix_world

    for mat_idx, mat_name in enumerate(MAT_ORDER):
        # Reveal everything, deselect everything
        bpy.ops.mesh.reveal(select=False)
        bpy.ops.mesh.select_all(action="DESELECT")

        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv["CleanUV"]

        if mat_name == "eye":
            unwrap_eye_planar(bm, uv_layer, mat_idx, mw)
            bmesh.update_edit_mesh(me)
            print(f"[reuv] Unwrapped {mat_name}: clean front-planar L/R eyes")
            continue

        # Mark exact 1-edge-wide seams for this material
        mark_seams_for_material(bm, mat_name, mat_idx, mw)

        # Isolate ONLY this material's faces (hide all other faces so unwrap packs ONLY this material!)
        n_sel = 0
        for f in bm.faces:
            if f.material_index == mat_idx:
                f.hide = False
                f.select = True
                n_sel += 1
            else:
                f.select = False
                f.hide = True
        bmesh.update_edit_mesh(me)

        if n_sel == 0:
            print(f"[reuv] WARNING: material {mat_name} has 0 faces!")
            continue

        bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.025)

        # Normalize this material's UVs to fill [0.03, 0.97]^2 cleanly
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv["CleanUV"]
        normalize_material_uvs(bm, uv_layer, mat_idx, pad=0.03)
        bmesh.update_edit_mesh(me)
        print(f"[reuv] Unwrapped {mat_name}: {n_sel} faces")

    bpy.ops.mesh.reveal(select=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def setup_bake_materials(mesh_obj: bpy.types.Object, src_img: bpy.types.Image, tex_dir: str):
    """Create 6 materials wired for Cycles EMIT baking from UVMap(albedo) -> CleanUV."""
    os.makedirs(tex_dir, exist_ok=True)
    mesh_obj.data.materials.clear()
    baked_images = {}

    for mat_name in MAT_ORDER:
        spec = MAT_SPECS[mat_name]
        res = spec["res"]
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        n_uv = nt.nodes.new("ShaderNodeUVMap")
        n_uv.uv_map = "UVMap"
        n_src = nt.nodes.new("ShaderNodeTexImage")
        n_src.image = src_img
        n_emit = nt.nodes.new("ShaderNodeEmission")
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")

        nt.links.new(n_uv.outputs["UV"], n_src.inputs["Vector"])
        nt.links.new(n_src.outputs["Color"], n_emit.inputs["Color"])
        nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])

        dst_img = bpy.data.images.new(name=f"{mat_name}_albedo", width=res, height=res, alpha=False)
        dst_img.colorspace_settings.name = "sRGB"
        n_dst = nt.nodes.new("ShaderNodeTexImage")
        n_dst.image = dst_img
        n_dst.select = True
        nt.nodes.active = n_dst

        mesh_obj.data.materials.append(mat)
        baked_images[mat_name] = dst_img

    return baked_images


def bake_all_textures(mesh_obj: bpy.types.Object, baked_images: dict[str, bpy.types.Image], tex_dir: str):
    """Bake all 6 material textures in one Cycles EMIT pass and save them to tex_dir."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    me = mesh_obj.data
    me.uv_layers["CleanUV"].active = True
    me.uv_layers["CleanUV"].active_render = True

    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj

    print("[reuv] Baking 6 albedo textures with Cycles EMIT...")
    bpy.ops.object.bake(
        type="EMIT",
        margin=16,
        margin_type="EXTEND",
        use_clear=True,
    )

    saved_paths = {}
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 95
    for mat_name, img in baked_images.items():
        out_path = os.path.join(tex_dir, f"{mat_name}_albedo.jpg")
        img.filepath_raw = out_path
        img.file_format = "JPEG"
        img.save_render(out_path)
        reloaded = bpy.data.images.load(out_path)
        reloaded.name = f"{mat_name}_albedo"
        reloaded.colorspace_settings.name = "sRGB"
        saved_paths[mat_name] = (out_path, reloaded)
        print(f"[reuv] Saved {out_path} ({os.path.getsize(out_path) // 1024} KB)")

    return saved_paths


def wire_final_pbr_materials(mesh_obj: bpy.types.Object, saved_paths: dict):
    """Replace temporary Emission bake graphs with clean glTF-standard Principled BSDF."""
    for mat_name in MAT_ORDER:
        spec = MAT_SPECS[mat_name]
        mat = bpy.data.materials[mat_name]
        nt = mat.node_tree
        nt.nodes.clear()

        n_tex = nt.nodes.new("ShaderNodeTexImage")
        n_tex.image = saved_paths[mat_name][1]
        n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        n_bsdf.inputs["Roughness"].default_value = spec["roughness"]
        n_bsdf.inputs["Metallic"].default_value = spec["metallic"]
        n_out = nt.nodes.new("ShaderNodeOutputMaterial")

        nt.links.new(n_tex.outputs["Color"], n_bsdf.inputs["Base Color"])
        nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])


def main():
    args = parse_args()
    clear_scene()

    print(f"[reuv] Importing {args.src}...")
    bpy.ops.import_scene.gltf(filepath=args.src)
    mesh_obj, arm_obj = find_mesh_and_armature()
    me = mesh_obj.data

    src_img = None
    for img in bpy.data.images:
        if img.size[0] > 0:
            src_img = img
            break
    if src_img is None:
        raise RuntimeError("No source texture image found in GLB")
    print(f"[reuv] Source mesh: {mesh_obj.name} ({len(me.vertices)} verts, {len(me.polygons)} faces), texture: {src_img.name} {list(src_img.size)}")

    if not me.uv_layers:
        raise RuntimeError("Source mesh has no UV map")
    me.uv_layers[0].name = "UVMap"
    me.uv_layers.active = me.uv_layers["UVMap"]

    # Step 1: Weld Meshy's UV-seam duplicate vertices (preserves loop UVs & vertex weights!)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"[reuv] After welding UV-seam duplicates: {len(me.vertices)} verts, {len(me.polygons)} faces")

    # Step 2: Segment faces into skin, hair, eye, tshirt, pants, shoes
    labels = segment_faces(mesh_obj, src_img)

    # Step 3: Create the 6 materials and assign face material indices + smooth shading
    baked_images = setup_bake_materials(mesh_obj, src_img, args.tex_dir)
    for fi, poly in enumerate(me.polygons):
        poly.material_index = int(labels[fi])
        poly.use_smooth = True

    # Step 4: Unwrap each material independently into CleanUV
    unwrap_all_materials(mesh_obj)

    # Step 5: Bake original albedo (UVMap) -> 6 clean textures (CleanUV)
    saved_paths = bake_all_textures(mesh_obj, baked_images, args.tex_dir)

    # Step 6: Wire clean Principled BSDF materials with distinct PBR roughness
    wire_final_pbr_materials(mesh_obj, saved_paths)

    # Step 7: Drop fragmented old UVMap and rename CleanUV -> UVMap
    me.uv_layers.remove(me.uv_layers["UVMap"])
    me.uv_layers["CleanUV"].name = "UVMap"
    me.uv_layers["UVMap"].active = True
    me.uv_layers["UVMap"].active_render = True

    mesh_obj.name = "Harishankar"
    me.name = "HarishankarMesh"
    if arm_obj is not None:
        arm_obj.name = "Armature"

    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=args.dst,
        export_format="GLB",
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=95,
        export_skins=True,
        export_animations=False,
    )
    print(f"[reuv] Exported {args.dst} ({os.path.getsize(args.dst) / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
