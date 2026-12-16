"""Minimal reader for binary FBX (7.x), enough to read a Mixamo-rigged mesh. Pure Python + numpy.

    fbx = Fbx(path)
    fbx.root                 # Node tree: .name, .props, .children
    fbx.objects              # id -> Node (Objects/*)
    fbx.links                # (child id, parent id, property) from Connections
    fbx.unit_scale           # GlobalSettings UnitScaleFactor (cm per unit)
    fbx.skinned_meshes()     # per mesh: positions, triangles, weights by bone name,
                             # bone bind matrices (world), bone hierarchy

Matrices are numpy 4x4, column vectors (FBX stores them column-major, as glTF does).
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

_ARRAY = {b"f": "<f4", b"d": "<f8", b"l": "<i8", b"i": "<i4", b"b": "<u1"}


class Node:
    __slots__ = ("name", "props", "children")

    def __init__(self, name, props, children):
        self.name, self.props, self.children = name, props, children

    def find(self, name):
        return next((c for c in self.children if c.name == name), None)

    def all(self, name):
        return [c for c in self.children if c.name == name]

    def __repr__(self):
        return f"Node({self.name}, {[p if not isinstance(p, np.ndarray) else p.shape for p in self.props][:4]})"


class Fbx:
    def __init__(self, path: str):
        data = open(path, "rb").read()
        if not data.startswith(b"Kaydara FBX Binary"):
            raise ValueError(f"{path}: not a binary FBX (export it as 'FBX Binary')")
        self.version = struct.unpack_from("<I", data, 23)[0]
        wide = self.version >= 7500
        self._data, self._wide = data, wide
        pos, top = 27, []
        while True:
            node, pos = self._node(pos)
            if node is None:
                break
            top.append(node)
        self.root = Node("", [], top)
        objs = self.root.find("Objects")
        self.objects = {o.props[0]: o for o in objs.children} if objs else {}
        conns = self.root.find("Connections")
        self.links = [(c.props[1], c.props[2], c.props[3] if len(c.props) > 3 else None)
                      for c in (conns.children if conns else []) if c.name == "C"]
        self.unit_scale = 1.0
        gs = self.root.find("GlobalSettings")
        if gs:
            for p in gs.find("Properties70").children:
                if p.props[0] == "UnitScaleFactor":
                    self.unit_scale = float(p.props[4])
        self.axes = {}
        if gs:
            for p in gs.find("Properties70").children:
                if p.props[0] in ("UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign"):
                    self.axes[p.props[0]] = int(p.props[4])

    # -------------------------------------------------------------- parsing

    def _node(self, pos):
        d = self._data
        if self._wide:
            end, nprops, _plen = struct.unpack_from("<QQQ", d, pos)
            pos += 24
        else:
            end, nprops, _plen = struct.unpack_from("<III", d, pos)
            pos += 12
        nlen = d[pos]
        pos += 1
        if end == 0:
            return None, pos
        name = d[pos:pos + nlen].decode("ascii", "replace")
        pos += nlen
        props = []
        for _ in range(nprops):
            v, pos = self._prop(pos)
            props.append(v)
        children = []
        while pos < end:
            c, pos = self._node(pos)
            if c is None:
                break
            children.append(c)
        return Node(name, props, children), end

    def _prop(self, pos):
        d = self._data
        t = d[pos:pos + 1]
        pos += 1
        if t == b"Y":
            return struct.unpack_from("<h", d, pos)[0], pos + 2
        if t == b"C":
            return bool(d[pos]), pos + 1
        if t == b"I":
            return struct.unpack_from("<i", d, pos)[0], pos + 4
        if t == b"F":
            return struct.unpack_from("<f", d, pos)[0], pos + 4
        if t == b"D":
            return struct.unpack_from("<d", d, pos)[0], pos + 8
        if t == b"L":
            return struct.unpack_from("<q", d, pos)[0], pos + 8
        if t in (b"S", b"R"):
            n = struct.unpack_from("<I", d, pos)[0]
            raw = d[pos + 4:pos + 4 + n]
            if t == b"S":
                raw = raw.decode("utf-8", "replace")
                if "\x00\x01" in raw:                       # "Name\x00\x01Class"
                    raw = raw.split("\x00\x01")[0]
            return raw, pos + 4 + n
        if t in _ARRAY:
            n, enc, clen = struct.unpack_from("<III", d, pos)
            pos += 12
            raw = d[pos:pos + clen]
            if enc == 1:
                raw = zlib.decompress(raw)
            return np.frombuffer(raw, _ARRAY[t], n).copy(), pos + clen
        raise ValueError(f"unknown FBX property type {t!r} at {pos - 1}")

    # -------------------------------------------------------------- scene

    def parents_of(self, oid):
        return [p for c, p, _ in self.links if c == oid]

    def children_of(self, oid):
        return [c for c, p, _ in self.links if p == oid]

    def name(self, oid):
        return self.objects[oid].props[1] if oid in self.objects else ""

    def skinned_meshes(self):
        """Each skinned Geometry: dict(name, positions (n,3) in FBX units of the geometry,
        geometry_bind (4x4 world of the mesh at bind), triangles (m,3), weights {bone: (idx, w)},
        bind {bone: 4x4 world at bind}, parent {bone: parent bone or None})."""
        out = []
        for gid, g in self.objects.items():
            if g.name != "Geometry" or g.find("Vertices") is None:
                continue
            P = g.find("Vertices").props[0].reshape(-1, 3).astype(float)
            pvi = g.find("PolygonVertexIndex").props[0].astype(np.int64)
            tris = triangulate(pvi)
            skins = [c for c in self.children_of(gid)
                     if c in self.objects and self.objects[c].name == "Deformer"
                     and self.objects[c].props[2] == "Skin"]
            weights, bind, geo_bind = {}, {}, None
            for s in skins:
                for cl in self.children_of(s):
                    cn = self.objects.get(cl)
                    if cn is None or cn.name != "Deformer" or cn.props[2] != "Cluster":
                        continue
                    bones = [b for b in self.children_of(cl) if self.objects.get(b) is not None
                             and self.objects[b].name == "Model"]
                    if not bones:
                        continue
                    bone = self.name(bones[0])
                    idx = cn.find("Indexes")
                    w = cn.find("Weights")
                    if idx is not None and w is not None:
                        weights[bone] = (idx.props[0].astype(np.int64), w.props[0].astype(float))
                    bind[bone] = cn.find("TransformLink").props[0].reshape(4, 4).T
                    geo_bind = cn.find("Transform").props[0].reshape(4, 4).T
            if not weights:
                continue
            models = {self.name(o): o for o, n in self.objects.items() if n.name == "Model"}
            parent = {}
            for b in models:
                ps = [p for p in self.parents_of(models[b]) if p in self.objects
                      and self.objects[p].name == "Model"]
                parent[b] = self.name(ps[0]) if ps else None
            mesh_models = [p for p in self.parents_of(gid) if p in self.objects]
            out.append(dict(name=self.name(mesh_models[0]) if mesh_models else self.name(gid),
                            positions=P, triangles=tris, weights=weights, bind=bind,
                            geometry_bind=geo_bind, parent=parent,
                            model_kind={b: self.objects[models[b]].props[2] for b in models}))
        return out


def triangulate(pvi: np.ndarray) -> np.ndarray:
    """FBX PolygonVertexIndex (last index of each polygon is ~i) -> fan triangles."""
    end = pvi < 0
    idx = np.where(end, ~pvi, pvi)
    stops = np.flatnonzero(end)
    starts = np.r_[0, stops[:-1] + 1]
    sizes = stops - starts + 1
    if (sizes == 3).all():
        return idx.reshape(-1, 3)
    tris = []
    for s, n in zip(starts, sizes):
        for k in range(1, n - 1):
            tris.append((idx[s], idx[s + k], idx[s + k + 1]))
    return np.array(tris, np.int64)
