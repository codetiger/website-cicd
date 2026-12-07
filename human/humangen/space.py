"""Every parameter of the model, as config entries and as one flat vector.

A person config has four sections of parameters (values in config units):

  phenotype   11  0..1 (age -1/3..1)     body type: gender, age, muscle, weight, height, ...
  shape      256  -1..1, 0 = none        local changes: face, torso, limbs, `measure-*` lengths
  expression  52  0..1                   ARKit facial actions
  pose       104  [x, y, z] degrees      per bone, from the rest pose, about body axes at the joint

`ParamSpace` maps a config to a vector (pose in radians) and back, and turns a
vector into the model's inputs without leaving torch, so an optimiser can fit
any subset of it (see `mask`) to reference images and write the result back as
a config. The order of the vector is the order of `entries`, which follows the
model's own label lists, so it is stable for one Anny version and rig.
"""
from __future__ import annotations

import dataclasses
import math
import re

import torch

SECTIONS = ("phenotype", "shape", "expression", "pose")

# Phenotypes: (lo, hi, doc). Anny interpolates between MakeHuman's macro targets at
# these anchors and clamps outside them.
PHENOTYPES = {
    "gender": (0.0, 1.0, "0 male, 1 female"),
    "age": (-1 / 3, 1.0, "-1/3 newborn, 0 baby, 1/3 child, 2/3 young adult, 1 old"),
    "muscle": (0.0, 1.0, "0 least, 0.5 average, 1 most muscle"),
    "weight": (0.0, 1.0, "0 least, 0.5 average, 1 most weight"),
    "height": (0.0, 1.0, "0 shortest, 1 tallest for the age"),
    "proportions": (0.0, 1.0, "0 idealised, 1 uncommon proportions"),
    "cupsize": (0.0, 1.0, "0 smallest, 0.5 average, 1 largest"),
    "firmness": (0.0, 1.0, "breast firmness: 0 least, 1 most"),
    "african": (0.0, 1.0, "ancestry blend weight (the three are normalised; all equal = even mix)"),
    "asian": (0.0, 1.0, "ancestry blend weight"),
    "caucasian": (0.0, 1.0, "ancestry blend weight"),
}

SIDES = {"l": "left", "r": "right"}


@dataclasses.dataclass(frozen=True)
class Entry:
    section: str
    name: str
    lo: float  # config units (pose: degrees)
    hi: float
    default: float
    group: str
    doc: str
    size: int = 1  # pose entries are [x, y, z]

    @property
    def scale(self) -> float:
        """Config units per vector unit."""
        return 180 / math.pi if self.section == "pose" else 1.0


def _shape_entry(label: str, negative: str) -> Entry:
    parts = label.split("-")
    side = SIDES.get(parts[0])
    region = parts[1] if side else parts[0]
    group = f"{region}.{parts[0].upper()}" if side else region
    plus = label.split("-")[-1]
    minus = negative.split("-")[-1]
    doc = f"+1 {plus}, -1 {minus}" + (f" ({side})" if side else "")
    return Entry("shape", label, -1.0, 1.0, 0.0, group, doc)


def _expression_entry(label: str) -> Entry:
    group = re.match(r"[a-z]+", label).group(0)
    return Entry("expression", label, 0.0, 1.0, 0.0, group, "ARKit blendshape, 0 off, 1 full")


def _pose_entry(bone: str) -> Entry:
    group = re.sub(r"[0-9]+(-[0-9]+)?", "", bone)
    doc = "[x, y, z] degrees from rest, about body axes at the joint (see README)"
    if bone == "root":
        doc = "whole body [x, y, z] degrees from rest, about the root joint"
    return Entry("pose", bone, -180.0, 180.0, 0.0, group, doc, size=3)


class ParamSpace:
    def __init__(self, model):
        self.model = model
        meta = model.to_model_data().metadata
        local = [l.split(":", 1)[1] for l in meta.blendshape_labels if l.startswith("local_change:")]
        negatives = dict(zip(local[::2], local[1::2]))  # (positive, negative) pairs

        entries: list[Entry] = []
        for label in model.phenotype_labels:
            lo, hi, doc = PHENOTYPES[label]
            entries.append(Entry("phenotype", label, lo, hi, 0.5, "phenotype", doc))
        entries += [_shape_entry(l, negatives[l]) for l in model.local_change_labels]
        entries += [_expression_entry(l) for l in model.facial_action_labels]
        entries += [_pose_entry(b) for b in model.bone_labels]
        self.entries = entries
        self.by_key = {(e.section, e.name): e for e in entries}

        offsets, o = [], 0
        for e in entries:
            offsets.append(o)
            o += e.size
        self.offsets = offsets
        self.dim = o
        self.dtype = model.template_vertices.dtype

        def per_element(f):
            return torch.tensor([f(e) / e.scale for e in entries for _ in range(e.size)], dtype=self.dtype)

        self.lower = per_element(lambda e: e.lo)
        self.upper = per_element(lambda e: e.hi)
        self.default = per_element(lambda e: e.default)
        self._slices = {s: self._section_slice(s) for s in SECTIONS}

    # ------------------------------------------------------------ names

    def names(self, section: str) -> list[str]:
        return [e.name for e in self.entries if e.section == section]

    def labels(self) -> list[str]:
        """One label per vector element: "shape.nose-scale-horiz-incr", "pose.head.x"."""
        out = []
        for e in self.entries:
            if e.size == 1:
                out.append(f"{e.section}.{e.name}")
            else:
                out += [f"{e.section}.{e.name}.{a}" for a in "xyz"]
        return out

    def _section_slice(self, section: str) -> slice:
        idx = [i for i, e in enumerate(self.entries) if e.section == section]
        return slice(self.offsets[idx[0]], self.offsets[idx[-1]] + self.entries[idx[-1]].size)

    def mask(self, *sections: str) -> torch.Tensor:
        """True for the vector elements of the given sections, e.g. to fit identity but not pose."""
        m = torch.zeros(self.dim, dtype=torch.bool)
        for s in sections:
            m[self._slices[s]] = True
        return m

    # ------------------------------------------------------------ config <-> vector

    def vector(self, values: dict[str, dict] | None = None) -> torch.Tensor:
        """Config values (sparse: missing = default) to a (dim,) vector."""
        x = self.default.clone()
        for section, items in (values or {}).items():
            for name, v in (items or {}).items():
                e = self.by_key[(section, name)]
                i = self.offsets[self.entries.index(e)]
                vals = v if e.size > 1 else [v]
                x[i : i + e.size] = torch.tensor([float(a) / e.scale for a in vals], dtype=self.dtype)
        return x

    def values(self, x: torch.Tensor, sparse: bool = True, digits: int = 4) -> dict[str, dict]:
        """A (dim,) vector back to config values; with `sparse`, only what differs from the default."""
        x = x.detach().cpu().to(torch.float64)
        out: dict[str, dict] = {s: {} for s in SECTIONS}
        for e, i in zip(self.entries, self.offsets):
            vals = [round(float(a) * e.scale, digits) + 0.0 for a in x[i : i + e.size]]
            if sparse and all(abs(v - e.default) < 0.5 * 10**-digits for v in vals):
                continue
            out[e.section][e.name] = vals if e.size > 1 else vals[0]
        return {s: v for s, v in out.items() if v or not sparse}

    def clamp(self, x: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(x, self.upper.to(x)), self.lower.to(x))

    # ------------------------------------------------------------ model inputs

    def inputs(self, x: torch.Tensor) -> dict:
        """Model keyword arguments for a (dim,) or (B, dim) vector, differentiable in x."""
        import roma

        if x.dim() == 1:
            x = x[None]
        b = x.shape[0]
        ph, sh, ex, po = (x[:, self._slices[s]] for s in SECTIONS)
        rot = roma.euler_to_rotmat("XYZ", po.reshape(b, -1, 3))  # (B, bones, 3, 3)
        pose = torch.zeros(b, rot.shape[1], 4, 4, dtype=x.dtype, device=x.device)
        pose[..., :3, :3] = rot
        pose[..., 3, 3] = 1.0
        return dict(
            pose_parameters=pose,
            phenotype_kwargs=ph,
            local_changes_kwargs=sh,
            facial_actions=ex,
        )

    def forward(self, x: torch.Tensor, **kw) -> dict:
        """Run the model. The pose rotations apply on top of each bone's rest pose.

        Anny's own pose parameters ("local-ref") put the root at the origin and are
        not the rest pose at identity. So the rest pose's parameters are recovered
        first (they depend on the shape) and each config rotation pre-multiplies the
        bone's: a rotation about body-aligned axes at the joint, the joint staying
        where it is. An empty pose is exactly the rest shape.
        """
        inp = self.inputs(x)
        rot = inp["pose_parameters"]
        eye = torch.eye(4, dtype=rot.dtype, device=rot.device).expand_as(rot)
        rest = self.model(**(inp | {"pose_parameters": eye}))["rest_bone_poses"]
        p_rest = self.model.get_pose_parameterization({"rest_bone_poses": rest, "bone_poses": rest}, "local-ref")
        pose = p_rest.clone()
        pose[..., :3, :3] = rot[..., :3, :3] @ p_rest[..., :3, :3]
        return self.model(**(inp | {"pose_parameters": pose}), pose_parameterization="local-ref", **kw)
