"""Split the raw Meshy export into per-material PBR textures with clean UVs, at full poly count.

This is the first stage of the character pipeline, before any decimation or rigging:

    harishankar_meshy.glb (615k tris, one 2048 atlas of ~320 islands)
      -> harishankar_split.glb (same 615k tris, 6 materials, clean UVs, lossless PNGs)

1. Welds Meshy's UV-seam vertex splits (the mesh is one closed manifold surface) and
   normalises it: feet on y=0, centred in x/z, `--height` tall (glTF axes).
2. Segments faces into skin, hair, eye, tshirt, pants, shoes from the albedo colour at each
   face plus position (the hair is grey and unsaturated; everything else is saturated).
3. Marks side seams along each part's own silhouette (local front/back or top/bottom
   midplane, small pockets merged), unwraps every material into its own UV space, evens texel density, scales the
   head up by `--head-boost` inside the skin texture, and packs.
4. Bakes the source atlas into each material's texture with Cycles EMIT (a pure colour
   transfer, no lighting), at a density above the source's so the resample loses nothing.
5. Recolours the grey hair to `--hair-color` (luminance-mapped, so strands survive), on the
   hair texture and on the grey fringe of the head skin.
6. Checks the bake (every face's colour, old UV vs new UV) and exports the GLB.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
        --python human/scripts/meshy_split.py -- \\
        --in human/harishankar/harishankar_meshy.glb \\
        --out human/harishankar/harishankar_split.glb \\
        --tex-dir human/harishankar/split
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

MAT_ORDER = ["skin", "hair", "eye", "tshirt", "pants", "shoes"]
MAT_SPECS = {
    "skin":   {"res": 2048, "roughness": 0.55},
    "hair":   {"res": 1024, "roughness": 0.48},
    "eye":    {"res": 256,  "roughness": 0.18},
    "tshirt": {"res": 2048, "roughness": 0.85},
    "pants":  {"res": 2048, "roughness": 0.88},
    "shoes":  {"res": 1024, "roughness": 0.52},
}
UV_MARGIN = 0.006    # island gap as a fraction of the texture (12 px at 2048)
BAKE_MARGIN = 16     # px of edge extension around islands
HAIR_REF_LUM = 96.0  # median luminance of Meshy's grey hair

T0 = time.time()


def log(msg: str):
    print(f"[split {time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--tex-dir", required=True)
    ap.add_argument("--height", type=float, default=1.72, help="character height in metres")
    ap.add_argument("--head-boost", type=float, default=1.5,
                    help="texel density of the head relative to the arms inside the skin texture")
    ap.add_argument("--hair-color", default="#1e1a18",
                    help="median hair colour after recolouring, or 'none' to keep Meshy's grey")
    ap.add_argument("--labels-out", help="optional .npy of per-face material indices")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- geometry

def import_and_normalise(path: str, height: float):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise RuntimeError(f"expected one mesh in {path}, found {len(meshes)}")
    obj = meshes[0]
    me = obj.data
    # Bake the object transform into the mesh so local == world.
    me.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)

    n0 = len(me.vertices)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.edges.ensure_lookup_table()
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(me)
    bm.free()
    log(f"welded {n0} -> {len(me.vertices)} verts, {len(me.polygons)} faces, {bad} non-manifold edges")

    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(0), co.max(0)
    s = height / (hi[2] - lo[2])          # Blender Z is up
    centre = (lo + hi) / 2
    m = Matrix.Diagonal((s, s, s, 1.0)) @ Matrix.Translation((-centre[0], -centre[1], -lo[2]))
    me.transform(m)
    me.update()
    log(f"normalised: scale {s:.5f}, {height} m tall")

    src_img = next((i for i in bpy.data.images if i.size[0] > 0), None)
    if src_img is None or not me.uv_layers:
        raise RuntimeError("source mesh needs a UV map and a base colour texture")
    me.uv_layers[0].name = "UVMap"
    obj.name, me.name = "Harishankar", "HarishankarMesh"
    return obj, src_img


def image_array(img) -> np.ndarray:
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def sample(arr: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample of an (h, w, c) array at uv in [0, 1] (v up, like Blender pixels)."""
    h, w = arr.shape[:2]
    x = np.clip(uv[:, 0] * w - 0.5, 0, w - 1)
    y = np.clip(uv[:, 1] * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx) * (1 - fy)
            + (arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx) * fy)


def mesh_arrays(me):
    nf = len(me.polygons)
    c = np.empty(nf * 3)
    me.polygons.foreach_get("center", c)
    c = c.reshape(-1, 3)
    pos = np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)        # glTF axes: x, y up, z front
    nrm = np.empty(nf * 3)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    nrm = np.stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]], 1)
    ls = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_total", lt)
    if not (lt == 3).all():
        raise RuntimeError("expected a triangle mesh")
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    loop_v = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loop_v)
    loop_e = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("edge_index", loop_e)
    # edge -> its two faces
    face_of_loop = np.repeat(np.arange(nf), 3)
    order = np.argsort(loop_e, kind="stable")
    le, lf = loop_e[order], face_of_loop[order]
    counts = np.bincount(le, minlength=len(me.edges))
    if not (counts == 2).all():
        raise RuntimeError("mesh is not closed and manifold after welding")
    edge_faces = lf.reshape(-1, 2)                         # row i = faces of edge i
    return pos, nrm, ls, edge_faces


def uv_of(me, layer: str) -> np.ndarray:
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers[layer].data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)


# --------------------------------------------------------------------------- segmentation

def components(mask: np.ndarray, pairs: np.ndarray) -> list[np.ndarray]:
    """Connected components of the masked faces (pairs = face adjacency), largest first."""
    lab = np.arange(len(mask))
    p = pairs[mask[pairs[:, 0]] & mask[pairs[:, 1]]]
    a, b = p[:, 0], p[:, 1]
    while True:
        old = lab.copy()
        m = np.minimum(lab[a], lab[b])
        np.minimum.at(lab, a, m)
        np.minimum.at(lab, b, m)
        lab = lab[lab]
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    l = lab[idx]
    o = np.argsort(l, kind="stable")
    comps = np.split(idx[o], np.flatnonzero(np.diff(l[o])) + 1)
    comps.sort(key=len, reverse=True)
    return comps


def segment(pos: np.ndarray, rgb: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Per-face index into MAT_ORDER. pos in glTF axes (feet y=0, 1.72 m), rgb 0..255."""
    x, y, z = pos.T
    r, g, b = rgb.T
    mx, mn = rgb.max(1), rgb.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    gb = (g - b) / np.maximum(r, 1)
    I = {k: i for i, k in enumerate(MAT_ORDER)}
    L = np.full(len(pos), I["skin"])

    # shoes: cream/white below the ankle, plus everything at sole level
    for c in components(((y < 0.115) & (lum > 115)) | (y < 0.045), pairs):
        if len(c) >= 200:
            L[c] = I["shoes"]
    # t-shirt: warm orange (green well above blue), torso + sleeves, one piece
    cand = (L == I["skin"]) & (y > 0.70) & (y < 1.40) & (np.abs(x) < 0.40) & (r > 70) & (gb > 0.195) & (sat > 0.4)
    L[components(cand, pairs)[0]] = I["tshirt"]
    # pants: dark denim between the shoes and the shirt
    for i, c in enumerate(components((L == I["skin"]) & (y < 0.80) & (lum < 115), pairs)):
        if i == 0 or (len(c) >= 50 and y[c].mean() < 0.75):
            L[c] = I["pants"]
    # hair: the unsaturated grey cap on the head, one piece (skin and stubble are saturated)
    cand = (L == I["skin"]) & (y > 1.38) & (sat < 0.25) & (lum > 30) & (lum < 215)
    L[components(cand, pairs)[0]] = I["hair"]
    # eyes: bright sclera seeds, grown through the non-skin faces of each eye opening
    box = (y > 1.49) & (y < 1.54) & (z > 0.11) & (np.abs(x) > 0.02) & (np.abs(x) < 0.085) & (L == I["skin"])
    grow = box & ~((sat > 0.42) & (lum > 60))
    m = box & (mn > 125) & ((r - b) < 60)
    a, bb = pairs[:, 0], pairs[:, 1]
    while True:
        add = np.zeros_like(m)
        add[a[m[bb] & grow[a]]] = True
        add[bb[m[a] & grow[bb]]] = True
        add &= ~m
        if not add.any():
            break
        m |= add
    L[m] = I["eye"]

    # clean-up: small stray islands join whatever surrounds them
    for _ in range(3):
        changed = 0
        for k, name in enumerate(MAT_ORDER):
            if name == "eye":
                continue
            comps = components(L == k, pairs)
            single = name in ("hair", "tshirt")
            for ci, c in enumerate(comps):
                if (single and ci == 0) or (not single and len(c) >= 400):
                    continue
                inside = np.zeros(len(L), bool)
                inside[c] = True
                sel = inside[a] ^ inside[bb]
                nb = np.where(inside[a[sel]], bb[sel], a[sel])
                lab = L[nb]
                lab = lab[lab != k]
                if len(lab):
                    L[c] = np.bincount(lab).argmax()
                    changed += 1
        if not changed:
            break
    # single-face specks take their neighbours' label
    for _ in range(3):
        cnt = np.zeros((len(L), len(MAT_ORDER)), int)
        np.add.at(cnt, (a, L[bb]), 1)
        np.add.at(cnt, (bb, L[a]), 1)
        flip = (cnt[np.arange(len(L)), L] == 0) & (L != I["eye"])
        L[flip] = cnt.argmax(1)[flip]

    log("segmented: " + ", ".join(
        f"{k}={int((L == i).sum())} ({len(components(L == i, pairs))} pc)" for i, k in enumerate(MAT_ORDER)))
    return L


def euler_characteristic(me, L: np.ndarray, edge_faces: np.ndarray, k: int) -> int:
    """V - E + F of material k's faces (disk 1, annulus 0, a hole or handle each subtract 1)."""
    tri = np.empty(len(me.polygons) * 3, dtype=np.int64)
    me.polygons.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    sel = L == k
    F = int(sel.sum())
    V = len(np.unique(tri[sel]))
    E = int((sel[edge_faces[:, 0]] | sel[edge_faces[:, 1]]).sum())
    return V - E + F


# --------------------------------------------------------------------------- seams

def midplane_side(pts: np.ndarray, axis: int, plane: tuple[int, int], cell: float) -> np.ndarray:
    """1 where a face lies above the local midplane of its own column.

    Faces are binned into `cell`-sized columns over the two `plane` axes; each column's
    midplane is halfway between its extreme faces along `axis`. That puts the seam on the
    part's own silhouette (the side seam of a shirt, the edge of a finger), not on a fixed plane.
    """
    keys = np.floor(pts[:, list(plane)] / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    v = pts[:, axis]
    lo = np.full(inv.max() + 1, np.inf)
    hi = np.full(inv.max() + 1, -np.inf)
    np.minimum.at(lo, inv, v)
    np.maximum.at(hi, inv, v)
    return (v >= (lo[inv] + hi[inv]) / 2).astype(np.int8)


def smooth_side(side: np.ndarray, members: np.ndarray, pairs: np.ndarray, passes: int):
    """Flip faces whose same-material neighbours all disagree with them (straightens seams)."""
    a, b = pairs[:, 0], pairs[:, 1]
    both = members[a] & members[b]
    a, b = a[both], b[both]
    for _ in range(passes):
        ones = np.zeros(len(side))
        tot = np.zeros(len(side))
        np.add.at(ones, a, side[b])
        np.add.at(ones, b, side[a])
        np.add.at(tot, a, 1)
        np.add.at(tot, b, 1)
        flip_to_1 = members & (side == 0) & (tot >= 2) & (ones == tot)
        flip_to_0 = members & (side == 1) & (tot >= 2) & (ones == 0)
        side[flip_to_1] = 1
        side[flip_to_0] = 0


def clean_side(side: np.ndarray, members: np.ndarray, pairs: np.ndarray, frac: float = 0.10):
    """Merge small pockets of a 0/1 partition into the other side, so each side is a few
    large regions (one UV island each) instead of hundreds of slivers."""
    for _ in range(6):
        flipped = 0
        for v in (0, 1):
            comps = components(members & (side == v), pairs)
            if not comps:
                continue
            big = len(comps[0])
            for c in comps[1:]:
                if len(c) < frac * big:
                    side[c] = 1 - v
                    flipped += 1
        if not flipped:
            break


def head_skin(L: np.ndarray, pos: np.ndarray, edge_faces: np.ndarray) -> np.ndarray:
    """The head + neck piece of the skin (the highest of its connected pieces; the others
    are the two forearms). By piece, not by height: the neck reaches below the shoulders' skin."""
    skin = L == MAT_ORDER.index("skin")
    comps = components(skin, edge_faces)
    top = max(comps, key=lambda c: pos[c, 1].max())
    m = np.zeros(len(L), bool)
    m[top] = True
    return m


def mark_seams(L: np.ndarray, pos: np.ndarray, nrm: np.ndarray, edge_faces: np.ndarray,
               head: np.ndarray) -> np.ndarray:
    """Seam mask over edges. Each partition is a per-face 0/1 (or -1 = not cut there)."""
    I = {k: i for i, k in enumerate(MAT_ORDER)}
    n = len(L)
    x, y, z = pos.T
    parts: list[np.ndarray] = []

    # skin, head + neck: one cut up the back midline from the collar to the nape hairline
    side = np.full(n, -1, np.int8)
    back = head & (z < -0.01) & (np.abs(x) < 0.25)
    side[back] = (x[back] >= 0).astype(np.int8)
    smooth_side(side, back, edge_faces, 2)
    clean_side(side, back, edge_faces)
    parts.append(side)

    # skin, forearms + hands: back of the arm / palm side, split on each finger's own midline
    arms = (L == I["skin"]) & ~head
    side = np.full(n, -1, np.int8)
    side[arms] = midplane_side(pos[arms], axis=1, plane=(0, 2), cell=0.004)
    smooth_side(side, arms, edge_faces, 2)
    clean_side(side, arms, edge_faces)
    parts.append(side)

    # tshirt, pants: front and back panels, cut along the side/shoulder/inseam silhouettes
    for name, cell in (("tshirt", 0.01), ("pants", 0.01)):
        m = L == I[name]
        side = np.full(n, -1, np.int8)
        side[m] = midplane_side(pos[m], axis=2, plane=(0, 1), cell=cell)
        smooth_side(side, m, edge_faces, 3)
        clean_side(side, m, edge_faces)
        parts.append(side)

    # shoes: sole vs upper, then a slit up the back of the heel
    m = L == I["shoes"]
    side = np.full(n, -1, np.int8)
    side[m] = (nrm[m, 1] < -0.55).astype(np.int8)
    smooth_side(side, m, edge_faces, 2)
    clean_side(side, m, edge_faces)
    parts.append(side)
    upper = m & (side == 0)
    side2 = np.full(n, -1, np.int8)
    for sgn in (1, -1):
        shoe = upper & (np.sign(x) == sgn)
        cx = x[shoe].mean()
        zback = z[shoe].min()
        heel = shoe & (z < zback + 0.05)
        side2[heel] = (x[heel] >= cx).astype(np.int8)
    smooth_side(side2, side2 >= 0, edge_faces, 1)
    clean_side(side2, side2 >= 0, edge_faces)
    parts.append(side2)
    # hair (a dome inside the hairline) and each eye are disks already: no cuts.

    f0, f1 = edge_faces[:, 0], edge_faces[:, 1]
    seam = np.zeros(len(edge_faces), bool)
    same = L[f0] == L[f1]
    for side in parts:
        s0, s1 = side[f0], side[f1]
        seam |= same & (s0 >= 0) & (s1 >= 0) & (s0 != s1)
    log(f"seams: {int(seam.sum())} edges")
    return seam


# --------------------------------------------------------------------------- unwrap

def set_face_flags(me, select: np.ndarray, hide: np.ndarray):
    me.polygons.foreach_set("select", select)
    me.polygons.foreach_set("hide", hide)
    tri = np.empty(len(me.polygons) * 3, dtype=np.int64)
    me.polygons.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    vsel = np.zeros(len(me.vertices), bool)
    vsel[tri[select].ravel()] = True
    vhid = np.ones(len(me.vertices), bool)
    vhid[tri[~hide].ravel()] = False
    me.vertices.foreach_set("select", vsel)
    me.vertices.foreach_set("hide", vhid)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    me.edges.foreach_set("select", vsel[ev[:, 0]] & vsel[ev[:, 1]])
    me.edges.foreach_set("hide", vhid[ev[:, 0]] | vhid[ev[:, 1]])
    me.update()


def unwrap(obj, L: np.ndarray, seam: np.ndarray, ls: np.ndarray, head: np.ndarray, head_boost: float):
    me = obj.data
    if "CleanUV" not in me.uv_layers:
        me.uv_layers.new(name="CleanUV")
    me.uv_layers.active = me.uv_layers["CleanUV"]
    me.edges.foreach_set("use_seam", seam)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    ts = bpy.context.scene.tool_settings
    ts.use_uv_select_sync = True
    ts.mesh_select_mode = (False, False, True)

    for k, name in enumerate(MAT_ORDER):
        sel = L == k
        bpy.ops.object.mode_set(mode="OBJECT")
        set_face_flags(me, sel, ~sel)
        bpy.ops.object.mode_set(mode="EDIT")
        t = time.time()
        bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=True, correct_aspect=True, margin=UV_MARGIN)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        if name == "skin" and head_boost != 1.0:
            bpy.ops.object.mode_set(mode="OBJECT")
            uv = uv_of(me, "CleanUV")
            faces = np.flatnonzero(head)
            loops = (ls[faces][:, None] + np.arange(3)).ravel()
            c = uv[loops].mean(0)
            uv[loops] = c + (uv[loops] - c) * head_boost
            me.uv_layers["CleanUV"].data.foreach_set("uv", uv.ravel())
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION",
                                margin=UV_MARGIN, shape_method="CONCAVE")
        log(f"unwrapped {name}: {int(sel.sum())} faces in {time.time() - t:.1f}s")

    bpy.ops.object.mode_set(mode="OBJECT")
    n = len(me.polygons)
    set_face_flags(me, np.zeros(n, bool), np.zeros(n, bool))


def uv_report(me, L, ls, res):
    """Texel density (px per cm) and UV coverage per material in CleanUV."""
    uv = uv_of(me, "CleanUV")
    area = np.empty(len(me.polygons))
    me.polygons.foreach_get("area", area)
    t = uv[(ls[:, None] + np.arange(3))]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    uva = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    out = {}
    for k, name in enumerate(MAT_ORDER):
        m = L == k
        r = res[name]
        dens = np.sqrt(uva[m].sum() * r * r / area[m].sum()) / 100
        out[name] = (dens, uva[m].sum())
        log(f"  {name:6s} {r}px: {dens:5.1f} px/cm, {uva[m].sum() * 100:4.1f}% of the texture used")
    return out


# --------------------------------------------------------------------------- bake

def bake(obj, src_img, L: np.ndarray) -> dict[str, bpy.types.Image]:
    me = obj.data
    me.materials.clear()
    targets = {}
    for name in MAT_ORDER:
        res = MAT_SPECS[name]["res"]
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "UVMap"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = src_img
        tex.interpolation = "Linear"
        emit = nt.nodes.new("ShaderNodeEmission")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        img = bpy.data.images.new(f"{name}_albedo", res, res, alpha=False)
        img.colorspace_settings.name = "sRGB"
        dst = nt.nodes.new("ShaderNodeTexImage")
        dst.image = img
        nt.nodes.active = dst
        me.materials.append(mat)
        targets[name] = img
    # Indices set while the mesh had no slots are clamped to 0 by Blender; set them again now.
    me.polygons.foreach_set("material_index", L.astype(np.int32))
    me.update()

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 8
    sc.cycles.use_denoising = False
    sc.view_settings.view_transform = "Standard"
    me.uv_layers["CleanUV"].active = True
    me.uv_layers["CleanUV"].active_render = True
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    t = time.time()
    bpy.ops.object.bake(type="EMIT", margin=BAKE_MARGIN, margin_type="EXTEND", use_clear=True)
    log(f"baked {len(targets)} textures in {time.time() - t:.1f}s")
    return targets


def srgb_bytes(img) -> np.ndarray:
    """The image's pixels as stored (sRGB 0..255), rows bottom-up like Blender."""
    return np.clip(image_array(img)[:, :, :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)


def hairline_mask(me, L, ls, edge_faces, res: int, rings: int = 7, grow_px: int = BAKE_MARGIN) -> np.ndarray:
    """Pixels of the skin texture within ~2 cm (`rings` face rings) of the hair, so the
    hairline fringe can be recoloured without touching grey elsewhere (the eye corners)."""
    I = {k: i for i, k in enumerate(MAT_ORDER)}
    a, b = edge_faces[:, 0], edge_faces[:, 1]
    near = L == I["hair"]
    for _ in range(rings):
        grow = near.copy()
        grow[a[near[b]]] = True
        grow[b[near[a]]] = True
        near = grow
    faces = np.flatnonzero(near & (L == I["skin"]))
    uv = uv_of(me, "CleanUV")
    tri = uv[(ls[faces][:, None] + np.arange(3))] * res - 0.5      # pixel centres
    mask = np.zeros((res, res), bool)
    for t in tri:
        x0, y0 = np.floor(t.min(0)).astype(int)
        x1, y1 = np.ceil(t.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, res - 1), min(y1, res - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        p = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
        (ax, ay), (bx, by), (cx, cy) = t
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (p[:, 0] - cx) + (cx - bx) * (p[:, 1] - cy)) / den
        w1 = ((cy - ay) * (p[:, 0] - cx) + (ax - cx) * (p[:, 1] - cy)) / den
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (1 - w0 - w1 >= -0.02)
        mask[p[inside, 1].astype(int), p[inside, 0].astype(int)] = True
    for _ in range(grow_px):    # cover the bake margin beyond the island edge
        g = mask.copy()
        g[1:] |= mask[:-1]; g[:-1] |= mask[1:]; g[:, 1:] |= mask[:, :-1]; g[:, :-1] |= mask[:, 1:]
        mask = g
    return mask


def recolour_hair(targets, hair_hex: str, fringe: np.ndarray):
    """Grey hair -> hair_hex by luminance (strands keep their contrast), also on the head
    skin's grey fringe at the hairline (`fringe` px only), so no grey halo is left behind."""
    tgt = np.array([int(hair_hex[i:i + 2], 16) for i in (1, 3, 5)], float)

    def mapped(rgb):
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        return np.clip(tgt * (lum[..., None] / HAIR_REF_LUM) ** 1.3, 0, 255)

    hair = image_array(targets["hair"])
    rgb = hair[:, :, :3] * 255
    hair[:, :, :3] = mapped(rgb) / 255
    targets["hair"].pixels.foreach_set(hair.ravel())

    skin = image_array(targets["skin"])
    rgb = skin[:, :, :3] * 255
    mx, mn = rgb.max(2), rgb.min(2)
    sat = (mx - mn) / np.maximum(mx, 1)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    w = np.clip((0.32 - sat) / 0.14, 0, 1) * (lum < 200) * (lum > 25) * fringe
    skin[:, :, :3] = (rgb * (1 - w[..., None]) + mapped(rgb) * w[..., None]) / 255
    targets["skin"].pixels.foreach_set(skin.ravel())
    log(f"hair recoloured to {hair_hex}; {int((w > 0.5).sum())} skin px at the hairline too")


def verify(me, L, ls, src_img, targets):
    """Compare every face's colour through the old UV/atlas and the new UV/texture."""
    src = image_array(src_img)[:, :, :3] * 255
    old, new = uv_of(me, "UVMap"), uv_of(me, "CleanUV")
    cent = lambda uv: uv[(ls[:, None] + np.arange(3))].mean(1)
    co, cn = cent(old), cent(new)
    for k, name in enumerate(MAT_ORDER):
        m = L == k
        a = sample(src, co[m])
        b = sample(srgb_bytes(targets[name]).astype(float), cn[m])
        d = np.abs(a - b).mean(1)
        log(f"  check {name:6s}: mean |diff| {d.mean():4.1f}/255, 99th pct {np.percentile(d, 99):4.1f}")


# --------------------------------------------------------------------------- output

def finish_materials(obj, targets, tex_dir: str):
    os.makedirs(tex_dir, exist_ok=True)
    for name in MAT_ORDER:
        img = targets[name]
        path = os.path.abspath(os.path.join(tex_dir, f"{name}_albedo.png"))
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
        mat = bpy.data.materials[name]
        nt = mat.node_tree
        nt.nodes.clear()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = MAT_SPECS[name]["roughness"]
        bsdf.inputs["Metallic"].default_value = 0.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        log(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def main():
    args = parse_args()
    obj, src_img = import_and_normalise(args.src, args.height)
    me = obj.data
    pos, nrm, ls, edge_faces = mesh_arrays(me)
    src = image_array(src_img)[:, :, :3] * 255
    old_uv = uv_of(me, "UVMap")
    rgb = sample(src, old_uv[(ls[:, None] + np.arange(3))].mean(1))

    L = segment(pos, rgb, edge_faces)
    if args.labels_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.labels_out)), exist_ok=True)
        np.save(args.labels_out, L)
    me.polygons.foreach_set("material_index", L.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(L), bool))
    for k, name in enumerate(MAT_ORDER):
        log(f"  {name:6s} euler characteristic {euler_characteristic(me, L, edge_faces, k)}")

    head = head_skin(L, pos, edge_faces)
    seam = mark_seams(L, pos, nrm, edge_faces, head)
    unwrap(obj, L, seam, ls, head, args.head_boost)
    uv_report(me, L, ls, {k: v["res"] for k, v in MAT_SPECS.items()})

    targets = bake(obj, src_img, L)
    verify(me, L, ls, src_img, targets)
    if args.hair_color.lower() != "none":
        fringe = hairline_mask(me, L, ls, edge_faces, MAT_SPECS["skin"]["res"])
        recolour_hair(targets, args.hair_color, fringe)
    finish_materials(obj, targets, args.tex_dir)

    me.uv_layers.remove(me.uv_layers["UVMap"])
    me.uv_layers["CleanUV"].name = "UVMap"
    me.uv_layers["UVMap"].active = True
    me.uv_layers["UVMap"].active_render = True
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=args.dst, export_format="GLB", export_texcoords=True, export_normals=True,
        export_materials="EXPORT", export_image_format="AUTO", export_animations=False,
    )
    log(f"exported {args.dst} ({os.path.getsize(args.dst) / 1e6:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)   # Blender --background otherwise exits 0 on a script error
