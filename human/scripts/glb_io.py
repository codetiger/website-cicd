"""Minimal GLB reading and rewriting with numpy, for the mesh tools in this folder.

Reads every primitive of a single-mesh GLB as arrays, and writes the same document back
with new primitive data. Materials, textures, images, nodes and any skin or animation
accessors are carried over unchanged; only the mesh's vertex and index data is replaced.
"""
from __future__ import annotations

import json
import struct

import numpy as np

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
COMPONENT_ID = {np.dtype(v): k for k, v in COMPONENT.items()}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
TYPE_OF = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


class Glb:
    def __init__(self, path: str):
        b = open(path, "rb").read()
        magic, _, _ = struct.unpack("<4sII", b[:12])
        if magic != b"glTF":
            raise ValueError(f"{path} is not a GLB")
        jl = struct.unpack("<I", b[12:16])[0]
        self.doc = json.loads(b[20:20 + jl])
        rest = b[20 + jl:]
        self.bin = rest[8:8 + struct.unpack("<I", rest[:4])[0]] if rest else b""
        if len(self.doc.get("meshes", [])) != 1:
            raise ValueError("expected exactly one mesh")

    def view_bytes(self, i: int) -> bytes:
        bv = self.doc["bufferViews"][i]
        o = bv.get("byteOffset", 0)
        return self.bin[o:o + bv["byteLength"]]

    def accessor(self, i: int) -> np.ndarray:
        a = self.doc["accessors"][i]
        dt = np.dtype(COMPONENT[a["componentType"]])
        n = WIDTH[a["type"]]
        bv = self.doc["bufferViews"][a["bufferView"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", dt.itemsize * n)
        if stride == dt.itemsize * n:
            arr = np.frombuffer(self.bin, dt, a["count"] * n, start).reshape(a["count"], n)
        else:
            raw = np.frombuffer(self.bin, np.uint8, stride * (a["count"] - 1) + dt.itemsize * n, start)
            arr = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * n), (stride, 1))
            arr = np.ascontiguousarray(arr).view(dt).reshape(a["count"], n)
        return arr.copy()

    def primitives(self) -> list[dict]:
        out = []
        for p in self.doc["meshes"][0]["primitives"]:
            if p.get("targets"):
                raise ValueError("morph targets are not supported")
            if p.get("mode", 4) != 4:
                raise ValueError("only triangle lists are supported")
            attrs = {k: self.accessor(v) for k, v in p["attributes"].items()}
            norm = {k: self.doc["accessors"][v].get("normalized", False) for k, v in p["attributes"].items()}
            idx = self.accessor(p["indices"]).ravel().astype(np.uint32) if "indices" in p \
                else np.arange(len(attrs["POSITION"]), dtype=np.uint32)
            out.append({"attributes": attrs, "normalized": norm, "indices": idx,
                        "material": p.get("material")})
        return out

    def material_names(self) -> list[str]:
        return [m.get("name", f"material{i}") for i, m in enumerate(self.doc.get("materials", []))]

    def base_colour_size(self, material: int | None) -> int:
        """Width in px of a material's base colour texture (texels per UV unit), 1024 if none."""
        try:
            tex = self.doc["materials"][material]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            img = self.doc["images"][self.doc["textures"][tex]["source"]]
            data = self.view_bytes(img["bufferView"])
        except (KeyError, IndexError, TypeError):
            return 1024
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">I", data[16:20])[0]
        i = 2
        while data[:2] == b"\xff\xd8" and i < len(data):          # JPEG: find the SOF marker
            mk, ln = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
            if mk in (0xC0, 0xC1, 0xC2):
                return struct.unpack(">H", data[i + 7:i + 9])[0]
            i += 2 + ln
        return 1024

    def write(self, path: str, prims: list[dict], ibm: dict[int, np.ndarray] | None = None):
        """Write this document with its mesh's primitives replaced by `prims`.

        `ibm` gives inverse bind matrices (n, 16) per skin index, for skins that are not
        backed by this file's own accessors (a skin copied in from another file)."""
        doc = json.loads(json.dumps(self.doc))
        chunks: list[bytes] = []
        views: list[dict] = []
        accessors: list[dict] = []
        size = 0

        def add_view(data: bytes, target: int | None = None) -> int:
            nonlocal size
            pad = (-size) % 4
            if pad:
                chunks.append(b"\0" * pad)
                size += pad
            v = {"buffer": 0, "byteOffset": size, "byteLength": len(data)}
            if target:
                v["target"] = target
            chunks.append(data)
            size += len(data)
            views.append(v)
            return len(views) - 1

        def add_accessor(arr: np.ndarray, normalized=False, target=None, minmax=False) -> int:
            arr = np.ascontiguousarray(arr)
            if arr.ndim == 1:
                arr = arr[:, None]
            a = {"bufferView": add_view(arr.tobytes(), target), "componentType": COMPONENT_ID[arr.dtype],
                 "count": len(arr), "type": TYPE_OF[arr.shape[1]]}
            if normalized:
                a["normalized"] = True
            if minmax:
                a["min"] = arr.min(0).astype(float).tolist()
                a["max"] = arr.max(0).astype(float).tolist()
            accessors.append(a)
            return len(accessors) - 1

        # accessors used outside the mesh (skins, animations) are copied as they are
        remap: dict[int, int] = {}

        def keep(i: int) -> int:
            if i not in remap:
                old = self.doc["accessors"][i]
                remap[i] = add_accessor(self.accessor(i), old.get("normalized", False),
                                        minmax="min" in old)
                accessors[remap[i]]["type"] = old["type"]
            return remap[i]

        for si, s in enumerate(doc.get("skins", [])):
            if ibm and si in ibm:
                s["inverseBindMatrices"] = add_accessor(np.ascontiguousarray(ibm[si], np.float32).reshape(-1, 16))
            elif "inverseBindMatrices" in s:
                s["inverseBindMatrices"] = keep(s["inverseBindMatrices"])
        for an in doc.get("animations", []):
            for sm in an["samplers"]:
                sm["input"], sm["output"] = keep(sm["input"]), keep(sm["output"])
        for img in doc.get("images", []):
            if "bufferView" in img:
                img["bufferView"] = add_view(self.view_bytes(img["bufferView"]))

        new_prims = []
        for p in prims:
            attrs = {}
            for k, arr in p["attributes"].items():
                attrs[k] = add_accessor(arr, p.get("normalized", {}).get(k, False), 34962, minmax=(k == "POSITION"))
            idx = p["indices"]
            idx = idx.astype(np.uint16 if idx.max() < 65535 else np.uint32)
            np_ = {"attributes": attrs, "indices": add_accessor(idx, target=34963), "mode": 4}
            if p.get("material") is not None:
                np_["material"] = p["material"]
            new_prims.append(np_)
        doc["meshes"][0]["primitives"] = new_prims
        doc["accessors"] = accessors
        doc["bufferViews"] = views
        binary = b"".join(chunks)
        binary += b"\0" * ((-len(binary)) % 4)
        doc["buffers"] = [{"byteLength": len(binary)}]
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * ((-len(js)) % 4)
        total = 12 + 8 + len(js) + 8 + len(binary)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js)
            f.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
