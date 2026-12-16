"""Halve (or any ratio) the character's triangles where it costs least, weighted by importance.

    harishankar_clean.glb -> harishankar_reduced.glb (same materials, UVs, textures)

Uses meshoptimizer's attribute-aware edge collapse (quadric error over position, normal and
UV). It only removes vertices, never moves them, so every kept vertex keeps its exact
position, UV and normal; UV seams and material edges collapse on both sides together, so
nothing cracks or tears.

Each region gets its own error budget, weight x E, and E is searched until the triangle count
hits `--ratio`. A low weight keeps a region detailed (the face), a high one lets it go first
(the hair: black, busy, forgiving). Regions: `face` (the skin piece holding the head, plus
the eyes), `hands` (the other skin pieces), and every other material by name. Vertices on a
border between regions stay put, so region edges keep their full detail.

Usage (human/.venv, needs meshoptimizer):
    human/.venv/bin/python human/scripts/mesh_reduce.py \\
        human/harishankar/harishankar_clean.glb -o human/harishankar/harishankar_reduced.glb --ratio 0.5
Then compare it against the input:
    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
        --python human/scripts/mesh_compare.py -- human/harishankar/harishankar_clean.glb \\
        human/harishankar/harishankar_reduced.glb
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_io import Glb  # noqa: E402

import meshoptimizer as mo  # noqa: E402

DEFAULT_WEIGHTS = "face=0.33,hands=0.5,hair=2,tshirt=1,pants=1,shoes=1"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--ratio", type=float, default=0.5, help="fraction of triangles to keep")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS,
                    help=f"region=weight,... error budget multipliers (default {DEFAULT_WEIGHTS})")
    ap.add_argument("--normal-weight", type=float, default=0.5, help="attribute weight of normals")
    ap.add_argument("--uv-weight", type=float, default=1.0, help="attribute weight of UVs")
    return ap.parse_args()


def components(n: int, tri: np.ndarray) -> np.ndarray:
    """Connected-piece label per vertex id (tri indexes welded vertex ids)."""
    lab = np.arange(n)
    a = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    b = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    while True:
        old = lab.copy()
        m = np.minimum(lab[a], lab[b])
        np.minimum.at(lab, a, m)
        np.minimum.at(lab, b, m)
        lab = lab[lab]
        lab = lab[lab]
        if np.array_equal(lab, old):
            return lab


def simplify(idx, pos, attrs, weights, lock, error):
    """meshopt_simplifyWithAttributes until `error` (relative to the mesh extent)."""
    dst = np.zeros(len(idx), np.uint32)
    # The PyPI binding (0.2.30a0) passes floats through ctypes untyped: wrap them.
    n = mo.simplify_with_attributes(dst, idx, pos, attrs, weights, vertex_lock=lock,
                                    target_index_count=0, target_error=ctypes.c_float(error), options=0)
    return dst[:n].copy()


def main():
    args = parse_args()
    t0 = time.time()
    glb = Glb(args.src)
    prims = glb.primitives()
    names = glb.material_names()
    for p in prims:
        if not {"POSITION", "NORMAL", "TEXCOORD_0"} <= set(p["attributes"]):
            raise SystemExit("every primitive needs POSITION, NORMAL and TEXCOORD_0")

    # one buffer over all primitives: their shared edges become seams meshopt keeps closed
    pos, nrm, uv, prim_of, idx = [], [], [], [], []
    off = 0
    for k, p in enumerate(prims):
        a = p["attributes"]
        pos.append(a["POSITION"].astype(np.float32))
        nrm.append(a["NORMAL"].astype(np.float32))
        uv.append(a["TEXCOORD_0"].astype(np.float32))
        prim_of.append(np.full(len(a["POSITION"]), k))
        idx.append(p["indices"] + off)
        off += len(a["POSITION"])
    pos, nrm, uv, prim_of, idx = (np.concatenate(x) for x in (pos, nrm, uv, prim_of, idx))
    pos = np.ascontiguousarray(pos)
    attrs = np.ascontiguousarray(np.hstack([nrm, uv]), np.float32)
    aw = np.array([args.normal_weight] * 3 + [args.uv_weight] * 2, np.float32)
    tri = idx.reshape(-1, 3)
    n_in = len(tri)

    # regions
    weights = dict(kv.split("=") for kv in args.weights.split(","))
    weights = {k: float(v) for k, v in weights.items()}
    mat_name = np.array([names[p["material"]] if p["material"] is not None else "" for p in prims])[prim_of]
    _, weld = np.unique(np.round(pos * 1e6).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    region = mat_name.astype(object)
    if "skin" in set(mat_name):
        skin = mat_name == "skin"
        skin_tri = tri[skin[tri[:, 0]]]
        piece = components(weld.max() + 1, weld[skin_tri])[weld]
        head = piece[skin][np.argmax(pos[skin, 1])]
        region[skin] = "hands"
        region[skin & (piece == head)] = "face"
    region[mat_name == "eye"] = "face"
    regions = sorted(set(region))
    rid = np.array([regions.index(r) for r in region])
    w_of = np.array([weights.get(r, 1.0) for r in regions])
    missing = [r for r in regions if r not in weights]
    if missing:
        print(f"[reduce] no weight for {missing}: using 1.0")

    # a vertex may only move inside its region: all its copies and triangles are in it
    lo = np.full(weld.max() + 1, len(regions))
    hi = np.full(weld.max() + 1, -1)
    np.minimum.at(lo, weld, rid)
    np.maximum.at(hi, weld, rid)
    mixed = np.zeros(len(pos), bool)
    t_rid = rid[tri[:, 0]]
    for c in range(3):
        mixed[tri[t_rid != rid[tri[:, c]], c]] = True
    mixed_pos = np.zeros(weld.max() + 1, bool)
    np.logical_or.at(mixed_pos, weld, mixed)
    free = (lo[weld] == hi[weld]) & ~mixed_pos[weld]

    scale = mo.simplify_scale(pos)

    def run(E: float) -> np.ndarray:
        out = idx.copy()
        for r in range(len(regions)):
            lock = (~(free & (rid == r))).astype(np.uint8)
            out = simplify(out, pos, attrs, aw, lock, w_of[r] * E / scale)
        return out

    target = n_in * args.ratio
    lo_e, hi_e = 1e-7, 0.05            # metres
    for _ in range(40):
        E = np.sqrt(lo_e * hi_e)
        n = len(run(E)) // 3
        if abs(n - target) / target < 0.002:
            break
        lo_e, hi_e = (E, hi_e) if n > target else (lo_e, E)
    out = run(E).reshape(-1, 3)
    print(f"[reduce] {n_in} -> {len(out)} triangles ({len(out) / n_in * 100:.1f}%), "
          f"base error budget E = {E * 1000:.3f} mm")
    t_rid_in, t_rid_out = rid[tri[:, 0]], rid[out[:, 0]]
    for r, name in enumerate(regions):
        a, b = int((t_rid_in == r).sum()), int((t_rid_out == r).sum())
        print(f"[reduce]   {name:7s} {a:7d} -> {b:7d} ({b / a * 100:3.0f}%)  budget {w_of[r] * E * 1000:.3f} mm")

    # back to one primitive per material, vertex-cache ordered, unused vertices dropped
    t_prim = prim_of[out]
    if not (t_prim == t_prim[:, :1]).all():
        raise SystemExit("a triangle spans two primitives: the seams did not hold")
    new_prims = []
    for k, p in enumerate(prims):
        local = (out[t_prim[:, 0] == k] - (np.flatnonzero(prim_of == k)[0])).astype(np.uint32).ravel()
        cached = np.zeros_like(local)
        mo.optimize_vertex_cache(cached, local, vertex_count=len(p["attributes"]["POSITION"]))
        order, first = np.unique(cached, return_index=True)
        used = order[np.argsort(first)]                     # vertices in first-use order
        remap = np.empty(len(p["attributes"]["POSITION"]), np.uint32)
        remap[used] = np.arange(len(used), dtype=np.uint32)
        new_prims.append({"attributes": {k2: v[used] for k2, v in p["attributes"].items()},
                          "normalized": p["normalized"], "indices": remap[cached],
                          "material": p["material"]})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    glb.write(args.out, new_prims)
    print(f"[reduce] wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
