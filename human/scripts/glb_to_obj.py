"""Convert a character GLB to a zip of OBJ + MTL + its textures (e.g. for upload to Mixamo).

Positions, UVs and normals are written exactly as stored. OBJ indexes them separately, so
the glTF's seam copies (same position, different UV) are welded back into one vertex: the
mesh stays connected in OBJ importers. One `usemtl` group per material; each material's
base colour texture is copied next to the .mtl, which references it by bare file name.

Usage (human/.venv):
    human/.venv/bin/python human/scripts/glb_to_obj.py human/harishankar/harishankar_reduced.glb \\
        -o human/harishankar/harishankar_reduced_obj.zip
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_io import Glb  # noqa: E402


def unique_rows(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact-value dedupe: (unique rows in first-seen order, index of each input row)."""
    u, first, inv = np.unique(a, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    return u[order], rank[inv.ravel()]


def rows(prefix: str, a: np.ndarray) -> str:
    return "".join(f"{prefix} " + " ".join(f"{x:.7g}" for x in r) + "\n" for r in a)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("-o", "--out", required=True, help="output .zip")
    ap.add_argument("--name", help="base name of the .obj/.mtl inside the zip (default: from src)")
    args = ap.parse_args()
    name = args.name or re.sub(r"\.glb$", "", os.path.basename(args.src))

    glb = Glb(args.src)
    prims = glb.primitives()
    mats = glb.material_names()

    P = np.concatenate([p["attributes"]["POSITION"] for p in prims]).astype(np.float32)
    N = np.concatenate([p["attributes"]["NORMAL"] for p in prims]).astype(np.float32)
    U = np.concatenate([p["attributes"]["TEXCOORD_0"] for p in prims]).astype(np.float32)
    U = np.stack([U[:, 0], 1.0 - U[:, 1]], 1)            # glTF v runs down, OBJ v runs up
    vp, ip = unique_rows(P)
    vt, it = unique_rows(U)
    vn, in_ = unique_rows(N)

    obj = io.StringIO()
    obj.write(f"# {name}: converted from {os.path.basename(args.src)}\n")
    obj.write(f"mtllib {name}.mtl\no {name}\n")
    obj.write(rows("v", vp))
    obj.write(rows("vt", vt))
    obj.write(rows("vn", vn))
    off = 0
    tris = 0
    files: dict[str, bytes] = {}
    mtl = io.StringIO()
    for p in prims:
        n = len(p["attributes"]["POSITION"])
        mname = mats[p["material"]] if p["material"] is not None else "default"
        obj.write(f"usemtl {mname}\ns 1\n")
        t = p["indices"].reshape(-1, 3).astype(np.int64) + off
        a, b, c = ip[t] + 1, it[t] + 1, in_[t] + 1
        obj.write("".join(f"f {a[k, 0]}/{b[k, 0]}/{c[k, 0]} {a[k, 1]}/{b[k, 1]}/{c[k, 1]} "
                          f"{a[k, 2]}/{b[k, 2]}/{c[k, 2]}\n" for k in range(len(t))))
        tris += len(t)
        off += n

    for i, mname in enumerate(mats):
        mtl.write(f"newmtl {mname}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nNs 10\nd 1\nillum 1\n")
        try:
            tex = glb.doc["materials"][i]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            img = glb.doc["images"][glb.doc["textures"][tex]["source"]]
            ext = ".png" if "png" in img.get("mimeType", "image/png") else ".jpg"
            fname = f"{mname}_albedo{ext}"
            files[fname] = glb.view_bytes(img["bufferView"])
            mtl.write(f"map_Kd {fname}\n")
        except (KeyError, IndexError, TypeError):
            pass
        mtl.write("\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.obj", obj.getvalue())
        z.writestr(f"{name}.mtl", mtl.getvalue())
        for fname, data in files.items():
            z.writestr(fname, data, compress_type=zipfile.ZIP_STORED)   # already compressed
    print(f"[obj] {tris} triangles, {len(vp)} positions, {len(vt)} uvs, {len(vn)} normals, "
          f"{len(mats)} materials, {len(files)} textures -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
