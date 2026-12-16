"""Measure how far a processed character GLB is from its reference, per material.

For every vertex of the reference (each UV-seam copy separately), finds the candidate's
triangles of the same material within SEAM_TOL of the nearest one, and reports:
  - distance to the candidate surface (mm)
  - texture shift: the candidate's UV there vs the reference's, in texels of the material
  - normal change: the candidate's interpolated normal vs the reference's (degrees)
  - colour change: the candidate's texture at its UV vs the reference's texture at the
    reference's UV (0..255). This is what a texture shift looks like on screen: across a
    UV seam the bake is continuous, so a match on the other side of the seam has the same
    colour even though its texel distance is large.
Taking the best of the nearby same-material triangles makes seams fair: a vertex on a UV
seam (or a material edge) is judged against its own side, whichever side that is.

Usage (Blender, for its BVH):
    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
        --python human/scripts/mesh_compare.py -- reference.glb candidate.glb
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import bpy

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_io import Glb  # noqa: E402

SEAM_TOL = 3e-4     # m: triangles this much further than the nearest still count


def load(path: str):
    g = Glb(path)
    names = g.material_names()
    P, N, U, M, T = [], [], [], [], []
    off = 0
    for p in g.primitives():
        a = p["attributes"]
        P.append(a["POSITION"].astype(np.float64))
        N.append(a["NORMAL"].astype(np.float64))
        U.append(a["TEXCOORD_0"].astype(np.float64))
        M.append(np.full(len(a["POSITION"]), p["material"]))
        T.append(p["indices"].reshape(-1, 3).astype(np.int64) + off)
        off += len(a["POSITION"])
    res = {i: g.base_colour_size(i) for i in range(len(names))}
    return g, names, res, *(np.concatenate(x) for x in (P, N, U, M, T))


def textures(g: Glb, n: int) -> dict[int, np.ndarray]:
    """Base colour of each material as (h, w, 3) 0..255, row 0 at the top (glTF v = 0)."""
    out = {}
    tmp = tempfile.mkdtemp()
    for i in range(n):
        try:
            tex = g.doc["materials"][i]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            img = g.doc["images"][g.doc["textures"][tex]["source"]]
        except (KeyError, IndexError):
            continue
        ext = ".png" if "png" in img.get("mimeType", "png") else ".jpg"
        path = os.path.join(tmp, f"{i}{ext}")
        with open(path, "wb") as f:
            f.write(g.view_bytes(img["bufferView"]))
        im = bpy.data.images.load(path)
        im.colorspace_settings.name = "Non-Color"         # keep the stored values
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        out[i] = px.reshape(h, w, 4)[::-1, :, :3] * 255.0
    return out


def colour(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = tex.shape[:2]
    x = min(max(uv[0] * w - 0.5, 0), w - 1)
    y = min(max(uv[1] * h - 0.5, 0), h - 1)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
            + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)


def bary(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-30:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.array([1 - v - w, v, w])


def main():
    ref, cand = sys.argv[sys.argv.index("--") + 1:][:2]
    rg, names, res, rP, rN, rU, rM, rT = load(ref)
    cg, cnames, _, cP, cN, cU, cM, cT = load(cand)
    rtex, ctex = textures(rg, len(names)), textures(cg, len(names))
    if cnames != names:
        raise SystemExit(f"materials differ: {names} vs {cnames}")
    t_mat = cM[cT[:, 0]]
    bvh = BVHTree.FromPolygons([Vector(p) for p in cP], cT.tolist())

    stats = {k: ([], [], [], []) for k in range(len(names))}
    off_material = 0
    for p, n, u, m in zip(rP, rN, rU, rM):
        vp = Vector(p)
        _, _, _, d0 = bvh.find_nearest(vp)
        hits = [h for h in bvh.find_nearest_range(vp, d0 + SEAM_TOL) if t_mat[h[2]] == m]
        if not hits:
            hits = [h for h in bvh.find_nearest_range(vp, d0 + 10 * SEAM_TOL) if t_mat[h[2]] == m]
        if not hits:
            off_material += 1
            continue
        dist = min(h[3] for h in hits)
        best = None
        c_ref = colour(rtex[m], u) if m in rtex else None
        c_err = None
        for loc, _, fi, _ in hits:
            tri = cT[fi]
            w = bary(np.array(loc), *cP[tri])
            uv_c = w @ cU[tri]
            texel = np.linalg.norm(uv_c - u) * res[m]
            if c_ref is not None:
                e = float(np.abs(colour(ctex[m], uv_c) - c_ref).max())
                c_err = e if c_err is None else min(c_err, e)
            if best is None or texel < best[0]:
                nn = w @ cN[tri]
                nn /= max(np.linalg.norm(nn), 1e-12)
                best = (texel, math.degrees(math.acos(max(-1.0, min(1.0, float(nn @ n))))))
        stats[m][0].append(dist * 1000)
        stats[m][1].append(best[0])
        stats[m][2].append(best[1])
        stats[m][3].append(c_err if c_err is not None else 0.0)

    r_tris = np.bincount(rM[rT[:, 0]], minlength=len(names))
    c_tris = np.bincount(t_mat, minlength=len(names))
    print(f"[compare] {ref} -> {cand}")
    print(f"[compare] triangles {len(rT)} -> {len(cT)} ({len(cT) / len(rT) * 100:.1f}%); "
          f"reference vertices with no same-material surface nearby: {off_material}")
    print(f"[compare] {'material':8s} {'triangles':>17s} | {'distance mm p50/p99/max':>24s} | "
          f"{'texels p99/max  >1':>18s} | {'normal deg p99/max':>18s} | colour p99/max >8")
    for k, name in enumerate(names):
        d, t, a, c = (np.array(x) for x in stats[k])
        print(f"[compare] {name:8s} {r_tris[k]:7d} -> {c_tris[k]:7d} | "
              f"{np.median(d):6.3f} {np.percentile(d, 99):6.3f} {d.max():6.3f}     | "
              f"{np.percentile(t, 99):5.2f} {t.max():6.2f} {int((t > 1).sum()):5d} | "
              f"{np.percentile(a, 99):6.2f} {a.max():6.1f}  | "
              f"{np.percentile(c, 99):5.1f} {c.max():5.1f} {int((c > 8).sum()):4d}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
