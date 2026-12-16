"""Give a new mesh the skeleton and skin weights of an already-rigged one (no Blender).

The rig can be a skinned .glb or a Mixamo .fbx ("FBX Binary", "With Skin", read by fbx_io.py).

    harishankar_reduced20.glb + new-rigg.fbx (Mixamo's rig of the 50% mesh)
      -> harishankar_rigged.glb (new mesh, materials, textures; Mixamo skeleton + weights)

Both meshes must be the same body in the same frame (the new mesh is checked against the
old one's bounding box). The skeleton (nodes, hierarchy, inverse bind matrices) is copied
as it is. Each vertex of the new mesh takes the weights of the nearest point on the old
mesh's surface, interpolated across that triangle, among triangles facing the same way
(so a finger can't take its neighbour's weights); then the 4 largest are kept and
renormalised. Seam copies of a vertex get identical weights, so nothing splits when bent.

`--check` poses both meshes with the same test pose (arms down, elbows and knees bent,
fingers curled, spine twisted) and reports how far the new mesh's skin ends up from the
old one's, against how far apart they are at rest: if the weights carried over, posing
must not open a gap.

Usage (human/.venv):
    human/.venv/bin/python human/scripts/rig_transfer.py human/harishankar/harishankar_reduced20.glb \\
        --rig human/harishankar/new-rigg.fbx -o human/harishankar/harishankar_rigged.glb --check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_io import Glb  # noqa: E402
from fbx_io import Fbx  # noqa: E402

T0 = time.time()


def log(msg: str):
    print(f"[rig {time.time() - T0:5.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- nearest point

def closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, all (n, 3). Returns (q, bary)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    n = len(p)
    w = np.zeros((n, 3))
    done = np.zeros(n, bool)

    def put(mask, bw):
        nonlocal done
        m = mask & ~done
        w[m] = bw[m] if bw.ndim == 2 else bw
        done |= m

    one = np.ones(n)
    zero = np.zeros(n)
    put((d1 <= 0) & (d2 <= 0), np.array([1.0, 0, 0]))                       # vertex a
    put((d3 >= 0) & (d4 <= d3), np.array([0, 1.0, 0]))                      # vertex b
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - v, v, zero], 1))  # edge ab
        put((d6 >= 0) & (d5 <= d6), np.array([0, 0, 1.0]))                  # vertex c
        t = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t, zero, t], 1))  # edge ac
        u = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.stack([zero, 1 - u, u], 1))  # edge bc
        den = 1.0 / (va + vb + vc)
        put(one > 0, np.stack([1 - (vb + vc) * den, vb * den, vc * den], 1))  # inside
    w = np.nan_to_num(w)
    q = a * w[:, :1] + b * w[:, 1:2] + c * w[:, 2:]
    return q, w


class Nearest:
    """Uniform-grid nearest-point queries against a triangle mesh."""

    def __init__(self, P: np.ndarray, T: np.ndarray, reach: float = 0.01, cell: float = 0.015):
        self.P, self.T = P, T
        self.cell, self.reach = cell, reach
        tri = P[T]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        lo = np.floor((tri.min(1) - reach) / cell).astype(np.int64)
        hi = np.floor((tri.max(1) + reach) / cell).astype(np.int64)
        keys, tris = [], []
        span = hi - lo + 1
        for dx in range(span[:, 0].max()):
            for dy in range(span[:, 1].max()):
                for dz in range(span[:, 2].max()):
                    d = np.array([dx, dy, dz])
                    ok = (d < span).all(1)
                    keys.append(self.key(lo[ok] + d))
                    tris.append(np.flatnonzero(ok))
        keys, tris = np.concatenate(keys), np.concatenate(tris)
        o = np.argsort(keys, kind="stable")
        self.keys, self.tris = keys[o], tris[o]

    @staticmethod
    def key(c: np.ndarray) -> np.ndarray:
        c = c + (1 << 20)
        return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]

    def query(self, p: np.ndarray, normals: np.ndarray | None = None, min_dot: float = 0.0,
              strict: bool = True):
        """For each point: (triangle, barycentric, distance, used_fallback). Points beyond
        `reach` raise when `strict`, else get triangle -1 and distance inf."""
        k = self.key(np.floor(p / self.cell).astype(np.int64))
        lo = np.searchsorted(self.keys, k, "left")
        hi = np.searchsorted(self.keys, k, "right")
        cnt = hi - lo
        if strict and (cnt == 0).any():
            raise RuntimeError(f"{int((cnt == 0).sum())} points are over {self.reach * 1000:.0f} mm "
                               "from the rigged mesh: are the two meshes in the same frame?")
        pid = np.repeat(np.arange(len(p)), cnt)
        tid = self.tris[np.repeat(lo - np.cumsum(np.r_[0, cnt[:-1]]), cnt) + np.arange(cnt.sum())]
        best_t = np.full(len(p), -1)
        best_w = np.zeros((len(p), 3))
        best_d = np.full(len(p), np.inf)
        fallback = np.zeros(len(p), bool)
        for s in range(0, len(pid), 2_000_000):
            pi, ti = pid[s:s + 2_000_000], tid[s:s + 2_000_000]
            tri = self.P[self.T[ti]]
            q, w = closest_on_triangles(p[pi], tri[:, 0], tri[:, 1], tri[:, 2])
            d = np.linalg.norm(q - p[pi], axis=1)
            if normals is not None:
                facing = (self.fn[ti] * normals[pi]).sum(1) >= min_dot
                d_eff = np.where(facing, d, d + 1.0)           # facing ones always win
            else:
                d_eff = d
            order = np.lexsort((d_eff, pi))
            first = np.r_[True, pi[order][1:] != pi[order][:-1]]
            sel = order[first]
            cur = d_eff[sel] < np.where(best_t[pi[sel]] >= 0, best_d[pi[sel]], np.inf)
            sel = sel[cur]
            best_t[pi[sel]] = ti[sel]
            best_w[pi[sel]] = w[sel]
            best_d[pi[sel]] = d_eff[sel]
        fallback = np.isfinite(best_d) & (best_d >= 1.0)
        best_d = np.where(fallback, best_d - 1.0, best_d)
        return best_t, best_w, best_d, fallback


# --------------------------------------------------------------------------- skeleton

def node_local(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, :3] *= np.array(n.get("scale", [1, 1, 1]))
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def world_matrices(nodes: list[dict]) -> list[np.ndarray]:
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    W: dict[int, np.ndarray] = {}

    def get(i):
        if i not in W:
            W[i] = (get(parent[i]) if i in parent else np.eye(4)) @ node_local(nodes[i])
        return W[i]

    return [get(i) for i in range(len(nodes))]


def rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


TEST_POSE = [   # (bone, world axis, degrees), applied parent-first
    ("Spine1", (0, 1, 0), 25), ("Neck", (1, 0, 0), 20),
    ("LeftArm", (0, 0, 1), -65), ("RightArm", (0, 0, 1), 65),
    ("LeftForeArm", (0, 1, 0), 80), ("RightForeArm", (0, 1, 0), -80),
    ("LeftHand", (0, 0, 1), -30),
    ("LeftHandIndex1", (0, 0, 1), -60), ("LeftHandMiddle1", (0, 0, 1), -60),
    ("LeftHandRing1", (0, 0, 1), -60), ("LeftHandPinky1", (0, 0, 1), -60),
    ("LeftUpLeg", (1, 0, 0), -60), ("LeftLeg", (1, 0, 0), 90), ("RightUpLeg", (1, 0, 0), 30),
]


def posed(nodes, joints, W, pose):
    """World matrices of the joints after rotating `pose` bones about their own heads."""
    children = {i: n.get("children", []) for i, n in enumerate(nodes)}
    name_to = {nodes[j]["name"].split(":")[-1]: j for j in joints}
    out = {j: W[j].copy() for j in joints}
    for bone, axis, deg in pose:
        j = name_to.get(bone)
        if j is None:
            continue
        pivot = out[j][:3, 3].copy()
        P = np.eye(4)
        P[:3, :3] = rot(axis, deg)
        P[:3, 3] = pivot - P[:3, :3] @ pivot
        stack = [j]
        while stack:
            k = stack.pop()
            if k in out:
                out[k] = P @ out[k]
            stack.extend(children[k])
    return np.array([out[j] for j in joints])


def skin(P, joints, weights, skin_mats, N=None):
    M = np.einsum("vk,vkab->vab", weights, skin_mats[joints])
    out = np.einsum("vab,vb->va", M[:, :3, :3], P) + M[:, :3, 3]
    if N is None:
        return out
    n = np.einsum("vab,vb->va", M[:, :3, :3], N)
    return out, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def mat_quat(m: np.ndarray) -> list[float]:
    """Quaternion (x, y, z, w) of the rotation in a 3x3 matrix (orthonormalised first)."""
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return [float(a) for a in q / np.linalg.norm(q)]


# --------------------------------------------------------------------------- rig sources
# Each returns: nodes (glTF nodes, one of them the skinned mesh node), scenes, skin (glTF skin
# without inverseBindMatrices), ibm (J, 4, 4), and the rigged surface in world space: SP (n, 3),
# ST (m, 3), SW (n, J) weights per vertex summing to 1.

def rig_from_glb(path):
    src = Glb(path)
    sdoc = src.doc
    if len(sdoc.get("skins", [])) != 1:
        raise SystemExit("the rig file needs exactly one skin")
    sk = sdoc["skins"][0]
    joints = sk["joints"]
    J = len(joints)
    nodes = sdoc["nodes"]
    W = world_matrices(nodes)
    ibm = src.accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    mesh_node = next(i for i, n in enumerate(nodes) if "skin" in n)
    err = np.abs(np.array([W[j] for j in joints]) @ ibm - W[mesh_node]).max()
    if err > 1e-4:
        raise SystemExit(f"rig is not at its bind pose (|joint world x inverse bind - mesh| = {err:.2g})")
    SP, ST, SW, off = [], [], [], 0
    for p in src.primitives():
        a = p["attributes"]
        pos = (W[mesh_node][:3, :3] @ a["POSITION"].T).T + W[mesh_node][:3, 3]
        dense = np.zeros((len(pos), J))
        jw = a["WEIGHTS_0"].astype(float)
        if a["WEIGHTS_0"].dtype != np.float32:
            jw /= np.iinfo(a["WEIGHTS_0"].dtype).max
        np.add.at(dense, (np.repeat(np.arange(len(pos)), 4), a["JOINTS_0"].astype(int).ravel()), jw.ravel())
        SP.append(pos)
        SW.append(dense)
        ST.append(p["indices"].reshape(-1, 3).astype(np.int64) + off)
        off += len(pos)
    SP, SW, ST = np.concatenate(SP), np.concatenate(SW), np.concatenate(ST)
    return dict(nodes=nodes, scenes=sdoc["scenes"], scene=sdoc.get("scene", 0), skin=dict(sk),
                ibm=ibm, SP=SP, ST=ST, SW=SW)


def rig_from_fbx(path):
    """A Mixamo FBX ("FBX Binary", "With Skin", T-pose): the skeleton at its bind pose
    (the file's BindPose), as glTF nodes under an `Armature` root, and the skin."""
    f = Fbx(path)
    meshes = f.skinned_meshes()
    if len(meshes) != 1:
        raise SystemExit(f"{path}: expected one skinned mesh, found {len(meshes)}")
    m = meshes[0]
    pose = next((o for o in f.objects.values() if o.name == "Pose" and o.props[2] == "BindPose"), None)
    if pose is None:
        raise SystemExit(f"{path}: no BindPose")
    bindpose = {f.name(c.find("Node").props[0]): c.find("Matrix").props[0].reshape(4, 4).T
                for c in pose.all("PoseNode")}
    bones = [b for b, k in m["model_kind"].items() if k == "LimbNode"]
    missing = [b for b in bones if b not in bindpose]
    if missing:
        raise SystemExit(f"{path}: bones without a bind pose: {missing[:5]}")
    for b, T in m["bind"].items():                       # clusters must agree with the BindPose
        if np.abs(T - bindpose[b]).max() > 1e-5:
            raise SystemExit(f"{path}: {b}'s cluster bind matrix differs from the BindPose")
    kids: dict[str | None, list[str]] = {}
    for b in bones:
        kids.setdefault(m["parent"][b] if m["parent"][b] in bones else None, []).append(b)
    order: list[str] = []

    def walk(b):
        order.append(b)
        for c in kids.get(b, []):
            walk(c)

    for r in kids.get(None, []):
        walk(r)
    J = len(order)
    jid = {b: i for i, b in enumerate(order)}
    Wb = np.array([bindpose[b] for b in order])
    nodes = []
    for i, b in enumerate(order):
        par = m["parent"][b] if m["parent"][b] in jid else None
        L = np.linalg.inv(Wb[jid[par]]) @ Wb[i] if par else Wb[i]
        sc = np.linalg.norm(L[:3, :3], axis=0)
        if np.abs(sc - 1).max() > 1e-4:
            raise SystemExit(f"{path}: bone {b} is scaled ({sc.round(4).tolist()}); not supported")
        n = {"name": b, "translation": [float(a) for a in L[:3, 3]], "rotation": mat_quat(L[:3, :3])}
        ch = [jid[c] for c in kids.get(b, [])]
        if ch:
            n["children"] = ch
        nodes.append(n)
    nodes.append({"name": m["name"], "mesh": 0, "skin": 0})
    nodes.append({"name": "Armature", "children": [J] + [jid[r] for r in kids.get(None, [])]})
    # rebuild world matrices from the TRS we wrote, so the inverse binds match them exactly
    W = world_matrices(nodes)
    ibm = np.linalg.inv(np.array([W[i] for i in range(J)]))
    mesh_at_bind = bindpose.get(m["name"], np.eye(4))
    P = m["positions"]
    SP = (mesh_at_bind[:3, :3] @ P.T).T + mesh_at_bind[:3, 3]
    SW = np.zeros((len(P), J))
    for b, (idx, w) in m["weights"].items():
        np.add.at(SW[:, jid[b]], idx, w)
    if (SW.sum(1) == 0).any():
        raise SystemExit(f"{path}: {int((SW.sum(1) == 0).sum())} vertices have no weights")
    return dict(nodes=nodes, scenes=[{"name": "Scene", "nodes": [J + 1]}], scene=0,
                skin={"name": "Armature", "joints": list(range(J))}, ibm=ibm,
                SP=SP, ST=m["triangles"], SW=SW)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mesh", help="the new, unrigged mesh (.glb)")
    ap.add_argument("--rig", required=True,
                    help="the rigged mesh to take the skeleton and weights from (.glb, or a Mixamo .fbx)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--check", action="store_true", help="pose both meshes and compare")
    ap.add_argument("--pose-out", help="with --check: also write the new mesh in the test pose (static .glb)")
    args = ap.parse_args()

    tgt = Glb(args.mesh)
    tprims = tgt.primitives()
    rig = (rig_from_fbx if args.rig.lower().endswith(".fbx") else rig_from_glb)(args.rig)
    nodes, sk, ibm = rig["nodes"], rig["skin"], rig["ibm"]
    joints = sk["joints"]
    J = len(joints)
    W = world_matrices(nodes)
    SP, ST, SW = rig["SP"], rig["ST"], rig["SW"]
    SW /= np.maximum(SW.sum(1, keepdims=True), 1e-12)

    # target: weld seam copies so they share weights
    TP = np.concatenate([p["attributes"]["POSITION"] for p in tprims]).astype(float)
    TN = np.concatenate([p["attributes"]["NORMAL"] for p in tprims]).astype(float)
    lo_s, hi_s, lo_t, hi_t = SP.min(0), SP.max(0), TP.min(0), TP.max(0)
    frame = max(np.abs(lo_s - lo_t).max(), np.abs(hi_s - hi_t).max())
    log(f"rig {os.path.basename(args.rig)}: {J} joints, {len(ST)} triangles; "
        f"mesh {os.path.basename(args.mesh)}: {len(TP)} vertices; bounding boxes differ by {frame * 1000:.1f} mm")
    if frame > 0.01:
        raise SystemExit("the two meshes are not in the same frame (bounding boxes differ by over 1 cm)")
    uniq, weld = np.unique(np.round(TP * 1e6).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    nU = weld.max() + 1
    UP = np.zeros((nU, 3))
    UP[weld] = TP
    UN = np.zeros((nU, 3))
    np.add.at(UN, weld, TN)
    UN /= np.maximum(np.linalg.norm(UN, axis=1, keepdims=True), 1e-12)

    near = Nearest(SP, ST)
    t, bw, dist, fb = near.query(UP, UN, min_dot=0.0)
    log(f"nearest surface: median {np.median(dist) * 1000:.2f} mm, 99% {np.percentile(dist, 99) * 1000:.2f}, "
        f"max {dist.max() * 1000:.2f}; {int(fb.sum())} vertices had no same-facing triangle nearby")
    if fb.mean() > 0.2:
        raise SystemExit("most vertices found no same-facing triangle: is the rig mesh's winding flipped?")

    w = np.einsum("vk,vkj->vj", bw, SW[ST[t]])
    top = np.argsort(-w, axis=1)[:, :4]
    tw = np.take_along_axis(w, top, 1)
    tw[tw < 1e-4] = 0
    lost = 1 - tw.sum(1)
    tw /= tw.sum(1, keepdims=True)
    order = np.argsort(top, axis=1)           # tidy: joints ascending
    top, tw = np.take_along_axis(top, order, 1), np.take_along_axis(tw, order, 1)
    log(f"weights: influences per vertex {np.bincount((tw > 0).sum(1), minlength=5)[1:].tolist()} (1..4); "
        f"weight beyond the 4 largest: max {lost.max():.3f}, mean {lost.mean():.4f}")

    # output: the new mesh's document with the old skeleton
    doc = json.loads(json.dumps(tgt.doc))
    doc["nodes"] = json.loads(json.dumps(nodes))
    for n in doc["nodes"]:
        if "mesh" in n:
            n["mesh"] = 0
            n["name"] = tgt.doc["nodes"][next(i for i, m in enumerate(tgt.doc["nodes"]) if "mesh" in m)].get("name", n["name"])
    doc["scenes"], doc["scene"] = rig["scenes"], rig["scene"]
    doc["skins"] = [dict(sk, inverseBindMatrices=0)]
    out_prims = []
    o = 0
    jdt = np.uint8 if J < 256 else np.uint16
    for p in tprims:
        n = len(p["attributes"]["POSITION"])
        idx = weld[o:o + n]
        attrs = dict(p["attributes"], JOINTS_0=top[idx].astype(jdt), WEIGHTS_0=tw[idx].astype(np.float32))
        out_prims.append({"attributes": attrs, "normalized": p["normalized"],
                          "indices": p["indices"], "material": p["material"]})
        o += n
    tgt.doc = doc
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tgt.write(args.out, out_prims, ibm={0: ibm.transpose(0, 2, 1).reshape(-1, 16)})
    log(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")

    if args.check:
        mats = posed(nodes, joints, W, TEST_POSE) @ ibm
        s_idx = np.argsort(-SW, 1)[:, :4]
        s_w = np.take_along_axis(SW, s_idx, 1)
        SPp = skin(SP, s_idx, s_w, mats)
        UPp = skin(UP, top, tw, mats)
        rest = Nearest(SP, ST, reach=0.015, cell=0.015).query(UP, strict=False)[2]
        pose = Nearest(SPp, ST, reach=0.015, cell=0.015).query(UPp, strict=False)[2]
        far = int((~np.isfinite(pose)).sum())
        if far:
            log(f"check: {far} vertices are over 15 mm from the old skin in the test pose")
        pose = np.where(np.isfinite(pose), pose, 0.015)
        log(f"check, rest:   new skin to old skin median {np.median(rest) * 1000:.2f} mm, "
            f"99% {np.percentile(rest, 99) * 1000:.2f}, max {rest.max() * 1000:.2f}")
        log(f"check, posed:  new skin to old skin median {np.median(pose) * 1000:.2f} mm, "
            f"99% {np.percentile(pose, 99) * 1000:.2f}, max {pose.max() * 1000:.2f}")
        worst = np.argsort(-(pose - rest))[:5]
        names = [nodes[j]["name"] for j in joints]
        for v in worst:
            log(f"  gap +{(pose[v] - rest[v]) * 1000:.2f} mm at {np.round(UP[v], 3).tolist()}, "
                f"mostly {names[top[v][np.argmax(tw[v])]]}")
        if args.pose_out:
            PP, PN = skin(TP, top[weld], tw[weld], mats, TN)
            stat = Glb(args.mesh)
            o, prims = 0, []
            for p in tprims:
                n = len(p["attributes"]["POSITION"])
                prims.append(dict(p, attributes=dict(p["attributes"], POSITION=PP[o:o + n].astype(np.float32),
                                                     NORMAL=PN[o:o + n].astype(np.float32))))
                o += n
            stat.write(args.pose_out, prims)
            log(f"wrote the test pose to {args.pose_out}")


if __name__ == "__main__":
    main()
