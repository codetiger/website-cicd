"""`python -m humangen check`: the generator's tests. Exit 1 on a failure.

1. config <-> vector round trip over random vectors
2. every file in people/ validates and builds
3. the exported skinning (glTF rules, 4 and 8 influences) reproduces Anny's posed mesh
4. the .glb parses and its accessors fit its buffer
5. gradients reach every section of the vector (what fitting to images needs)
6. the ragdoll (export.ragdoll): every bone in a part, masses add up, shapes and joints sane
7. the clothes' cloth proxies (drape.py): bound to the skin, weights, limits, culled skin
"""
from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import torch

from .build import build
from .config import Export, Person, load
from .gltf import skin, write_glb
from .model import load_model
from .space import ParamSpace

HERE = Path(__file__).resolve().parent.parent
failures: list[str] = []


def ok(cond: bool, msg: str):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def run() -> int:
    failures.clear()
    model = load_model("anny")
    space = ParamSpace(model)
    g = torch.Generator().manual_seed(1)

    print("round trip")
    for _ in range(5):
        x = space.lower + (space.upper - space.lower) * torch.rand(space.dim, generator=g, dtype=space.dtype)
        y = space.vector(space.values(x, sparse=False, digits=9))
        ok(torch.allclose(x, y, atol=1e-7), f"vector -> config -> vector, max error {float((x - y).abs().max()):.1e}")
    ok(space.values(space.default) == {}, "the default vector writes an empty config")

    print("people/")
    for f in sorted((HERE / "people").glob("*.yaml")):
        try:
            build(load(f))
            ok(True, f"{f.name} builds")
        except Exception as e:  # noqa: BLE001
            ok(False, f"{f.name}: {e}")

    print("skinning parity (exported weights and bones vs Anny's own posed mesh)")
    pose = {
        "root": [0, 0, 20], "spine03": [10, 0, 5], "neck02": [0, 15, 0], "head": [-10, 20, 0],
        "upperarm01.L": [0, 0, -60], "lowerarm01.L": [0, 0, 40], "upperarm01.R": [30, 0, 50],
        "upperleg01.L": [-40, 0, 0], "lowerleg01.L": [60, 0, 0], "finger2-1.R": [0, 0, 30],
    }
    values = {"phenotype": {"gender": 0.2, "muscle": 0.8}, "shape": {"measure-upperleg-height-incr": 0.5}, "pose": pose}
    for k, tol_max in ((8, 2e-3), (4, 15e-3)):
        person = Person(Path("<check>"), "anny", values, Export(expressions="bake", influences=k), "")
        r = build(person)
        err = np.linalg.norm(skin(r) - r.reference, axis=1)
        ok(err.max() < tol_max, f"{k} influences: max {err.max() * 1000:.2f} mm, mean {err.mean() * 1000:.3f} mm")
    exact = Person(Path("<check>"), "anny", {"pose": pose}, Export(expressions="bake", influences=8), "")
    r = build(exact)
    rest_err = np.abs(r.world - np.linalg.inv(r.inverse_bind)).max()
    ok(rest_err > 0.1, f"the pose moves the exported bones (up to {rest_err:.2f})")

    print("morph targets")
    person = Person(Path("<check>"), "anny", {"expression": {"jawOpen": 1.0}}, Export(), "")
    r = build(person)
    baked = build(Person(Path("<check>"), "anny", {"expression": {"jawOpen": 1.0}}, Export(expressions="bake"), ""))
    err = np.abs(skin(r) - skin(baked)).max()
    ok(len(r.morph_names) == 52 and err < 1e-6, f"52 morphs; jawOpen as a morph = baked (max {err:.1e} m)")

    print("glb")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.glb"
        size = write_glb(r, path)
        raw = path.read_bytes()
        magic, version, total = struct.unpack("<4sII", raw[:12])
        jlen, _ = struct.unpack("<I4s", raw[12:20])
        doc = json.loads(raw[20 : 20 + jlen])
        blen, _ = struct.unpack("<I4s", raw[20 + jlen : 28 + jlen])
        views_fit = all(v["byteOffset"] + v["byteLength"] <= blen for v in doc["bufferViews"])
        ok(magic == b"glTF" and version == 2 and total == size == len(raw) and views_fit, f"header, chunks and views fit ({size / 1e6:.1f} MB)")
        ok(len(doc["skins"][0]["joints"]) == len(model.bone_labels), f"{len(doc['nodes']) - 1} bone nodes + mesh node")

        clothed = build(load(HERE / "people" / "harishankar.yaml"))
        cpath = Path(d) / "clothed.glb"
        csize = write_glb(clothed, cpath)
        craw = cpath.read_bytes()
        cmagic, cver, ctot = struct.unpack("<4sII", craw[:12])
        cjlen, _ = struct.unpack("<I4s", craw[12:20])
        cdoc = json.loads(craw[20 : 20 + cjlen])
        cblen, _ = struct.unpack("<I4s", craw[20 + cjlen : 28 + cjlen])
        cviews_fit = all(v["byteOffset"] + v["byteLength"] <= cblen for v in cdoc["bufferViews"])
        mats = {m["name"] for m in cdoc["materials"]}
        pants_v = clothed.positions[np.unique(clothed.primitives["pants"])]
        tshirt_v = clothed.positions[np.unique(clothed.primitives["tshirt"])]
        bounds_ok = (
            pants_v[:, 1].min() < 0.15 and pants_v[:, 1].max() > 0.95
            and tshirt_v[:, 1].min() < 1.08 and tshirt_v[:, 1].max() > 1.45
        )
        ok(
            cmagic == b"glTF" and cver == 2 and ctot == csize == len(craw) and cviews_fit
            and {"tshirt", "pants"} <= mats and len(cdoc.get("textures", [])) >= 4 and bounds_ok,
            f"clothed glb valid ({csize / 1e6:.1f} MB, {len(cdoc.get('textures', []))} textures, mats={sorted(mats)})",
        )

        print("cloth")
        from .drape import triangle_frame

        c = clothed.cloth
        n_nodes = len(c["position"])
        gv = np.unique(np.concatenate([clothed.primitives[g["name"]].ravel() for g in c["garments"]]))
        ok(
            all(g["count"] >= 300 for g in c["garments"]) and cdoc["asset"]["extras"]["cloth"]["nodes"] == n_nodes,
            "proxies: " + ", ".join(f"{g['name']} {g['count']} nodes" for g in c["garments"]),
        )
        links = np.concatenate([c["edges"].ravel(), c["bends"].ravel()])
        nodes_ok = clothed.cloth_nodes[gv].max() < n_nodes and links.max() < n_nodes
        sums = clothed.cloth_weights[gv].sum(1)
        ok(nodes_ok and np.abs(sums - 1).max() < 1e-4, "every garment vertex follows nodes that exist, weights sum to 1")
        # the binding the room evaluates: the skin point plus the offset in the triangle's frame
        t = c["tri"]
        a, b, cc = (clothed.positions[t[:, i]] for i in range(3))
        on = c["bary"][:, :1] * a + c["bary"][:, 1:2] * b + c["bary"][:, 2:] * cc
        rebuilt = on + np.einsum("kji,kj->ki", triangle_frame(a, b, cc), c["offset"])
        err = np.abs(rebuilt - c["position"]).max()
        ok(err < 1e-6, f"the skin binding gives back every node at rest (max error {err:.1e} m)")
        ok(
            (c["max_distance"] > 0).all() and (c["pull"] > 0).all() and (c["backstop"] <= c["offset"][:, 2] + 1e-9).all(),
            f"limits sane (reach {c['max_distance'].min() * 100:.1f}..{c['max_distance'].max() * 100:.1f} cm, backstop under each node at rest)",
        )
        skin_left = len(clothed.primitives["skin"])
        culled = len(build(load(HERE / "people" / "buddy.yaml")).primitives["skin"]) - skin_left
        ok(culled > 4000, f"skin under the clothes culled ({culled} triangles)")
        pants_mat = next(m for m in cdoc["materials"] if m["name"] == "pants")
        ok(not pants_mat.get("doubleSided"), "the jeans (a closed shell) are single-sided")
        skin_mat = next(m for m in cdoc["materials"] if m["name"] == "skin")
        ok(
            "baseColorTexture" in skin_mat["pbrMetallicRoughness"]
            and "metallicRoughnessTexture" in skin_mat["pbrMetallicRoughness"]
            and "normalTexture" in skin_mat,
            "textured skin material carries albedo, roughness and normal maps",
        )

    print("ragdoll")
    import math

    person = load(HERE / "people" / "buddy.yaml")
    r = build(person)
    rd = r.extras["ragdoll"]
    parts = rd["parts"]
    owned = [b for p in parts for b in p["bones"]]
    ok(sorted(owned) == sorted(r.bones), f"{len(parts)} parts own all {len(r.bones)} bones once")
    total = sum(p["mass"] for p in parts)
    ok(abs(total - r.extras["measurements"]["mass_kg"]) < 0.05, f"part masses add up to the body's ({total:.2f} kg)")
    ok(all(p["parent"] < i for i, p in enumerate(parts)) and parts[0]["parent"] == -1, "parents come first, one root")
    sizes_ok = all((p["shape"]["type"] == "capsule" and 0.02 < p["shape"]["r"] < 0.2) or
                   (p["shape"]["type"] == "box" and all(0.01 < h < 0.2 for h in p["shape"]["half"])) for p in parts)
    ok(sizes_ok, "shape sizes between 2 and 20 cm")
    lo = min(p["position"][1] + (min(p["shape"]["a"][1], p["shape"]["b"][1]) - p["shape"]["r"] if p["shape"]["type"] == "capsule"
             else p["shape"]["center"][1] - p["shape"]["half"][1]) for p in parts)
    ok(-0.02 < lo < 0.03, f"the lowest shape is at the soles ({lo * 1000:.0f} mm)")
    joints_ok = all(j["twistMin"] <= 0 <= j["twistMax"] and 0 < j["planeHalfCone"] <= math.pi and 0 < j["normalHalfCone"] <= math.pi
                    for j in (p["joint"] for p in parts[1:]))
    ok(joints_ok, "every joint's limits hold its rest pose")
    left = {p["name"]: p for p in parts}
    mirrored = all(abs(left[n]["position"][0] + left[n.replace(".L", ".R")]["position"][0]) < 0.01 for n in left if n.endswith(".L"))
    ok(mirrored, "left and right parts mirror each other")

    print("gradients")
    x = space.default.clone().requires_grad_(True)
    out = space.forward(x)
    loss = out["vertices"][0, :, 2].max() - out["vertices"][0, :, 2].min() + out["vertices"][0].pow(2).sum() * 1e-3
    loss.backward()
    for s in ("phenotype", "shape", "expression", "pose"):
        gs = x.grad[space.mask(s)]
        ok(bool(torch.isfinite(gs).all()) and float(gs.abs().sum()) > 0, f"{s}: {int((gs != 0).sum())}/{gs.numel()} non-zero")

    print(f"\n{'FAILED: ' + str(len(failures)) if failures else 'all passed'}")
    return 1 if failures else 0
