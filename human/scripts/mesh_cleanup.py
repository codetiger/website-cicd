"""Lossless (error-bounded) cleanup of the split character mesh: no reshaping, only removal.

    harishankar_split.glb -> harishankar_clean.glb (same materials, UVs and textures)

1. Welds the glTF seam splits back together and merges vertices closer than `--merge-dist`.
2. Removes vertices that sit on a flat patch: each one's fan of faces is replaced by a
   triangulation of its ring, if all three of these stay within bounds, *accumulated* over
   every removal that touched the area (so passes can't drift):
     - distance from the removed vertex to the new surface   <= --max-dist (mm)
     - texture shift at that point, in texels of its material <= --max-texel
     - change in face normal                                  <= --max-angle (deg)
   Vertices on a UV seam or a material boundary are never removed, so islands and
   material edges stay exactly where they are. Kept vertices keep their original normals
   (exported as custom normals), so the normal bound is on what is actually shaded.
3. Checks every original vertex against the result (distance, texel shift, normal) and
   exports.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
        --python human/scripts/mesh_cleanup.py -- \\
        --in human/harishankar/harishankar_split.glb \\
        --out human/harishankar/harishankar_clean.glb
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import closest_point_on_tri

T0 = time.time()


def log(msg: str):
    print(f"[clean {time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--merge-dist", type=float, default=0.1, help="mm; merge vertices closer than this")
    ap.add_argument("--max-dist", type=float, default=0.01, help="mm of surface deviation")
    ap.add_argument("--max-texel", type=float, default=0.05, help="texels of texture shift")
    ap.add_argument("--max-angle", type=float, default=0.1, help="degrees of normal change")
    ap.add_argument("--passes", type=int, default=12)
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- helpers

def tex_res(mat) -> int:
    """Width of the base colour texture of a material (texels per UV unit)."""
    if mat and mat.use_nodes:
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.size[0] > 0:
                return n.image.size[0]
    return 1024


def bary(p: Vector, a: Vector, b: Vector, c: Vector) -> tuple[float, float, float]:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
    d20, d21 = v2.dot(v0), v2.dot(v1)
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-30:
        return 1.0, 0.0, 0.0
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return 1.0 - v - w, v, w


def ear_clip(pts2: list[tuple[float, float]]) -> list[tuple[int, int, int]] | None:
    """Triangulate a simple CCW polygon (ring order). None if it isn't simple/CCW."""
    idx = list(range(len(pts2)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) > 0 and cross(b, c, p) > 0 and cross(c, a, p) > 0

    tris = []
    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 100:
            return None
        best = None
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts2[i0], pts2[i1], pts2[i2]
            area = cross(a, b, c)
            if area <= 1e-14:
                continue
            if any(inside(pts2[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            # prefer the fattest ear (beauty-ish, avoids slivers)
            la, lb, lc = math.dist(a, b), math.dist(b, c), math.dist(c, a)
            q = area / max(la * la + lb * lb + lc * lc, 1e-30)
            if best is None or q > best[0]:
                best = (q, k)
        if best is None:
            return None
        k = best[1]
        tris.append((idx[k - 1], idx[k], idx[(k + 1) % len(idx)]))
        idx.pop(k)
    tris.append((idx[0], idx[1], idx[2]))
    return tris


# --------------------------------------------------------------------------- removal

class Cleaner:
    def __init__(self, bm: bmesh.types.BMesh, res: list[int], args):
        self.bm = bm
        self.uv = bm.loops.layers.uv.active
        self.res = res
        self.max_dist = args.max_dist / 1000.0
        self.max_texel = args.max_texel
        self.max_cos = math.cos(math.radians(args.max_angle))
        self.max_angle = args.max_angle
        # accumulated error bounds carried by each face
        self.e_dist = bm.faces.layers.float.new("e_dist")
        self.e_tex = bm.faces.layers.float.new("e_tex")
        self.e_ang = bm.faces.layers.float.new("e_ang")
        self.n0 = bm.verts.layers.float_vector["orig_normal"]

    def fan(self, v):
        """Ordered ring (CCW seen from outside) with each ring vertex's UV, or None."""
        if v.is_boundary or not v.is_manifold or len(v.link_faces) < 3:
            return None
        faces = list(v.link_faces)
        mat = faces[0].material_index
        if any(f.material_index != mat or len(f.verts) != 3 for f in faces):
            return None
        uv_v = None
        nxt, uvs = {}, {}
        for l in v.link_loops:
            u = l[self.uv].uv
            if uv_v is None:
                uv_v = u.copy()
            elif (u - uv_v).length > 1e-7:
                return None                      # v is on a UV seam
            a, b = l.link_loop_next, l.link_loop_prev
            nxt[a.vert] = b.vert
            for ll in (a, b):
                w = ll.vert
                uw = ll[self.uv].uv
                if w in uvs and (uvs[w] - uw).length > 1e-7:
                    return None                  # a spoke of the fan is a UV seam
                uvs[w] = uw.copy()
        start = next(iter(nxt))
        ring = [start]
        while True:
            w = nxt.get(ring[-1])
            if w is None:
                return None
            if w is start:
                break
            ring.append(w)
            if len(ring) > len(nxt):
                return None
        if len(ring) != len(faces):
            return None
        return faces, ring, uvs, uv_v, mat

    def try_remove(self, v) -> bool:
        got = self.fan(v)
        if got is None:
            return False
        faces, ring, uvs, uv_v, mat = got
        # the fan must be flat
        n = Vector((0, 0, 0))
        for f in faces:
            n += f.normal * f.calc_area()
        if n.length < 1e-20:
            return False
        n.normalize()
        prior_ang = max(f[self.e_ang] for f in faces)
        if min(f.normal.dot(n) for f in faces) < self.max_cos:
            return False
        # project the ring onto the fan's plane and triangulate it
        t1 = (ring[0].co - v.co)
        t1 = (t1 - n * t1.dot(n)).normalized()
        t2 = n.cross(t1)
        pts2 = [((w.co - v.co).dot(t1), (w.co - v.co).dot(t2)) for w in ring]
        tris = ear_clip(pts2)
        if tris is None:
            return False
        # a diagonal that already exists elsewhere would make the mesh non-manifold
        ring_set = set(ring)
        for a, b, c in tris:
            for i, j in ((a, b), (b, c), (c, a)):
                if (j - i) % len(ring) in (1, len(ring) - 1):
                    continue
                if self.bm.edges.get((ring[i], ring[j])) is not None:
                    return False
        # errors at v against the new surface
        best = None
        ang = 0.0
        for a, b, c in tris:
            A, B, C = ring[a].co, ring[b].co, ring[c].co
            tn = (B - A).cross(C - A)
            if tn.length < 1e-20:
                return False
            tn.normalize()
            for f in faces:
                ang = max(ang, math.degrees(math.acos(max(-1.0, min(1.0, tn.dot(f.normal))))))
            p = closest_point_on_tri(v.co, A, B, C)
            d = (p - v.co).length
            if best is None or d < best[0]:
                best = (d, p, a, b, c)
        d, p, a, b, c = best
        if ang + prior_ang > self.max_angle:
            return False
        prior_d = max(f[self.e_dist] for f in faces)
        if d + prior_d > self.max_dist:
            return False
        wa, wb, wc = bary(p, ring[a].co, ring[b].co, ring[c].co)
        # shading: the original normals of the ring, interpolated at v, against v's own
        ni = (Vector(ring[a][self.n0]) * wa + Vector(ring[b][self.n0]) * wb
              + Vector(ring[c][self.n0]) * wc).normalized()
        dn = math.degrees(math.acos(max(-1.0, min(1.0, ni.dot(Vector(v[self.n0]))))))
        ang = max(ang, dn)
        if ang + prior_ang > self.max_angle:
            return False
        uvp = uvs[ring[a]] * wa + uvs[ring[b]] * wb + uvs[ring[c]] * wc
        tex = (uvp - uv_v).length * self.res[mat]
        prior_t = max(f[self.e_tex] for f in faces)
        if tex + prior_t > self.max_texel:
            return False

        # commit
        smooth = faces[0].smooth
        bmesh.ops.delete(self.bm, geom=[v], context="VERTS")
        for a, b, c in tris:
            f = self.bm.faces.new((ring[a], ring[b], ring[c]))
            f.material_index = mat
            f.smooth = smooth
            for l in f.loops:
                l[self.uv].uv = uvs[l.vert]
            f[self.e_dist] = d + prior_d
            f[self.e_tex] = tex + prior_t
            f[self.e_ang] = ang + prior_ang
            f.normal_update()
        return True

    def run(self, passes: int):
        for p in range(passes):
            self.bm.verts.ensure_lookup_table()
            verts = list(self.bm.verts)
            blocked = set()
            removed = 0
            for v in verts:
                if not v.is_valid or v in blocked:
                    continue
                nbrs = [e.other_vert(v) for e in v.link_edges]
                if self.try_remove(v):
                    removed += 1
                    blocked.update(nbrs)     # an independent set per pass
            log(f"pass {p + 1}: removed {removed} verts -> {len(self.bm.verts)} verts, {len(self.bm.faces)} faces")
            if removed == 0:
                break


# --------------------------------------------------------------------------- check

def snapshot(me):
    """Per-vertex position, normal, UV and material (vertices on seams/boundaries skipped)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()          # same normal computation as the result is checked with
    uv = bm.loops.layers.uv.active
    rows = []
    for v in bm.verts:
        loops = list(v.link_loops)
        mats = {l.face.material_index for l in loops}
        u0 = loops[0][uv].uv
        if len(mats) != 1 or any((l[uv].uv - u0).length > 1e-7 for l in loops):
            continue
        rows.append((v.co.copy(), v.normal.copy(), u0.copy(), mats.pop()))
    bm.free()
    return rows


def check(me_before_rows, bm_after: bmesh.types.BMesh, res: list[int]):
    """Every original vertex against the result, shaded with the normals that get exported."""
    bm_after.faces.ensure_lookup_table()
    n0 = bm_after.verts.layers.float_vector["orig_normal"]
    bvh = BVHTree.FromBMesh(bm_after)
    uv = bm_after.loops.layers.uv.active
    dist, tex, ang, wrong_mat = [], [], [], 0
    for co, nrm, u0, mat in me_before_rows:
        loc, _, fi, d = bvh.find_nearest(co)
        f = bm_after.faces[fi]
        if f.material_index != mat:
            wrong_mat += 1
            continue
        A, B, C = (l.vert.co for l in f.loops)
        wa, wb, wc = bary(loc, A, B, C)
        ls = list(f.loops)
        up = ls[0][uv].uv * wa + ls[1][uv].uv * wb + ls[2][uv].uv * wc
        nn = (Vector(ls[0].vert[n0]) * wa + Vector(ls[1].vert[n0]) * wb
              + Vector(ls[2].vert[n0]) * wc).normalized()
        dist.append(d * 1000)
        tex.append((up - u0).length * res[mat])
        ang.append(math.degrees(math.acos(max(-1.0, min(1.0, nn.dot(nrm))))))
    dist, tex, ang = map(np.array, (dist, tex, ang))
    log(f"check over {len(dist)} original vertices: "
        f"distance max {dist.max():.4f} mm (99.9% {np.percentile(dist, 99.9):.4f}), "
        f"texture shift max {tex.max():.3f} texel, normal change max {ang.max():.3f} deg "
        f"(99.9% {np.percentile(ang, 99.9):.3f}), off-material {wrong_mat}")


# --------------------------------------------------------------------------- main

def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=args.src)
    obj = next(o for o in bpy.data.objects if o.type == "MESH")
    me = obj.data
    res = [tex_res(m) for m in me.materials]
    log(f"loaded {len(me.vertices)} verts, {len(me.polygons)} faces; textures {res}")
    if me.has_custom_normals:
        # The stored normals are dropped at the end: show they match the geometry's own.
        cn = np.empty(len(me.loops) * 3)
        me.corner_normals.foreach_get("vector", cn)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        vn = np.empty(len(me.vertices) * 3)
        me.vertex_normals.foreach_get("vector", vn)
        dots = np.clip((cn.reshape(-1, 3) * vn.reshape(-1, 3)[lv]).sum(1), -1, 1)
        a = np.degrees(np.arccos(dots))
        log(f"stored normals vs geometry normals: mean {a.mean():.3f} deg, "
            f"99.9% {np.percentile(a, 99.9):.3f}, max {a.max():.3f}")

    bm = bmesh.new()
    bm.from_mesh(me)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    log(f"welded glTF seam splits: {n0} -> {len(bm.verts)} verts")
    bm.to_mesh(me)
    before = snapshot(me)

    n1 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=args.merge_dist / 1000.0)
    log(f"merged vertices closer than {args.merge_dist} mm: {n1 - len(bm.verts)}")

    bm.normal_update()
    n0 = bm.verts.layers.float_vector.new("orig_normal")
    for v in bm.verts:
        v[n0] = v.normal
    Cleaner(bm, res, args).run(args.passes)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    log(f"result: {len(bm.verts)} verts, {len(bm.faces)} faces, non-manifold edges {bad}")
    check(before, bm, res)

    for name in ("e_dist", "e_tex", "e_ang"):
        bm.faces.layers.float.remove(bm.faces.layers.float[name])
    bm.verts.ensure_lookup_table()
    normals = [tuple(v[n0]) for v in bm.verts]
    bm.verts.layers.float_vector.remove(n0)
    bm.to_mesh(me)
    bm.free()
    # Every kept vertex keeps the normal it had before: shading at the vertices is unchanged.
    me.normals_split_custom_set_from_vertices(normals)
    me.update()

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
        sys.exit(1)
