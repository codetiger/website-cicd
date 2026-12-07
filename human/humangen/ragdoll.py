"""A ragdoll for a rigged person: body parts with collision shapes, masses and joint limits.

The parts, their bones, mass shares and joint ranges come from `ragdoll.yaml` (Mixamo rig).
Shapes are fitted to the rest-pose vertices each part's bones move most. Joint limits are
turned from body terms (flex, abduct, twist, bend in degrees) into the frames and angles of
a Jolt `SwingTwistConstraint`, in world space at the rest pose, as Jolt's ragdolls take them.

Everything is in the glTF frame (metres, Y up, facing +z, the character's left on +x). Each
part's body sits at the head of its lead bone, unrotated, so its shape is given relative to
that point. Bones follow their part: bone world = body world * rest bone world (translation
removed, as the body is at the bone head).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

TABLE = Path(__file__).resolve().parent.parent / "ragdoll.yaml"
PREFIX = "mixamorig:"
SHAPES = ("capsule-along", "capsule-across", "capsule-up", "box")
X, Y, Z = np.eye(3)
# A hinge must be this bent in the rest pose to tell which way it bends (degrees).
MIN_HINGE_REST = 5.0


class RagdollError(ValueError):
    pass


def load_table(path: Path = TABLE) -> tuple[list[dict], str]:
    """The parts of `ragdoll.yaml`, `.L` parts followed by their mirrored `.R`, and the file text."""
    text = path.read_text()
    data = yaml.safe_load(text) or {}
    if data.get("version") != 1:
        raise RagdollError(f"{path}: version must be 1")
    parts: list[dict] = []
    for p in data.get("parts") or []:
        parts.append(p)
        if p["name"].endswith(".L"):
            parts.append(_mirror(p))
    names = [p["name"] for p in parts]
    for i, p in enumerate(parts):
        if p.get("shape") not in SHAPES:
            raise RagdollError(f"{path}: {p['name']}: shape must be one of {', '.join(SHAPES)}")
        if "parent" in p and p["parent"] not in names[:i]:
            raise RagdollError(f"{path}: {p['name']}: parent {p['parent']!r} must be a part listed before it")
        if ("parent" in p) != ("joint" in p):
            raise RagdollError(f"{path}: {p['name']}: every part but the root has a parent and a joint")
    if sum(1 for p in parts if "parent" not in p) != 1:
        raise RagdollError(f"{path}: exactly one part (the root) has no parent")
    total = sum(float(p["mass"]) for p in parts)
    if abs(total - 1) > 1e-3:
        raise RagdollError(f"{path}: the mass shares add up to {total:.4f}, not 1")
    return parts, text


def _mirror(p: dict) -> dict:
    def side(s: str) -> str:
        return s[:-2] + ".R" if s.endswith(".L") else s

    q = dict(p, name=side(p["name"]), bones=[b.replace("Left", "Right") for b in p["bones"]])
    if "parent" in p:
        q["parent"] = side(p["parent"])
    return q


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _rotate(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    """v turned about a unit axis by `deg` (right-handed, Rodrigues)."""
    a = math.radians(deg)
    return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))


def _square(axis: np.ndarray, to: np.ndarray) -> np.ndarray:
    """`axis` made square to the unit vector `to`."""
    return _unit(axis - np.dot(axis, to) * to)


def _quat(m: np.ndarray) -> list[float]:
    """(x, y, z, w) of a rotation matrix whose columns are the frame's axes."""
    from .gltf import mat_to_trs

    full = np.eye(4)
    full[:3, :3] = m
    return mat_to_trs(full)[1]


def _round(v) -> list[float]:
    return [round(float(a), 5) for a in v]


def build_ragdoll(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray, bones: list[str],
                  rest_world: np.ndarray, mass: float, table: Path = TABLE) -> dict:
    """The ragdoll as JSON-ready data for `asset.extras.ragdoll` (see the module docstring)."""
    parts, _ = load_table(table)
    index = {b: i for i, b in enumerate(bones)}
    owner = np.full(len(bones), -1)
    for pi, p in enumerate(parts):
        for b in p["bones"]:
            j = index.get(PREFIX + b)
            if j is None:
                raise RagdollError(f"{table}: {p['name']}: no bone {PREFIX + b} in this rig (the ragdoll needs `rig: mixamo`)")
            if owner[j] >= 0:
                raise RagdollError(f"{table}: bone {b} is in both {parts[owner[j]]['name']} and {p['name']}")
            owner[j] = pi
    if (owner < 0).any():
        missing = [bones[j] for j in np.nonzero(owner < 0)[0]]
        raise RagdollError(f"{table}: bones in no part: {', '.join(missing)}")

    # each vertex belongs to the part whose bones move it most
    share = np.zeros((len(positions), len(parts)))
    for k in range(joints.shape[1]):
        np.add.at(share, (np.arange(len(positions)), owner[joints[:, k]]), weights[:, k])
    vpart = share.argmax(1)

    names = [p["name"] for p in parts]
    heads = [rest_world[index[PREFIX + p["bones"][0]]][:3, 3] for p in parts]
    children = {i: [c for c, q in enumerate(parts) if q.get("parent") == p["name"]] for i, p in enumerate(parts)}

    # each part's axis: towards its (only) child's joint, else along its lead bone
    axes = []
    for i, p in enumerate(parts):
        lead = rest_world[index[PREFIX + p["bones"][0]]]
        if p["shape"] in ("capsule-across", "capsule-up"):
            axes.append(Y.copy())
        elif p["shape"] == "box":
            toe = [b for b in p["bones"] if b != p["bones"][0]]
            axes.append(_unit(rest_world[index[PREFIX + toe[0]]][:3, 3] - heads[i]) if toe else _unit(lead[:3, 1]))
        elif len(children[i]) == 1:
            axes.append(_unit(heads[children[i][0]] - heads[i]))
        else:
            axes.append(_unit(lead[:3, 1]))  # Blender / Mixamo bones point along their y

    out_parts = []
    for i, p in enumerate(parts):
        v = positions[vpart == i]
        if len(v) < 20:
            raise RagdollError(f"{table}: {p['name']}: only {len(v)} vertices move with it")
        shape = _fit(p["shape"], v, heads[i], axes[i])
        part = {
            "name": p["name"],
            "bones": [PREFIX + b for b in p["bones"]],
            "parent": names.index(p["parent"]) if "parent" in p else -1,
            "mass": round(float(p["mass"]) * mass, 4),
            "position": _round(heads[i]),
            "shape": shape,
        }
        if "parent" in p:
            pi = names.index(p["parent"])
            part["joint"] = _joint(p, heads[i], axes[i], axes[pi])
        out_parts.append(part)
    return {"version": 1, "mass": round(mass, 3), "parts": out_parts}


def _fit(kind: str, v: np.ndarray, head: np.ndarray, d: np.ndarray) -> dict:
    """A capsule or box round the vertices `v`, relative to the part's body (at `head`, unrotated)."""
    pct = np.percentile
    if kind == "capsule-along":
        rel = v - head
        t = rel @ d
        perp = rel - np.outer(t, d)
        lo, hi = pct(t, 2), pct(t, 98)
        mid = (t > lo + 0.2 * (hi - lo)) & (t < hi - 0.2 * (hi - lo))
        c = perp[mid].mean(0) if mid.sum() > 10 else perp.mean(0)  # the flesh is off the bone a little
        r = float(pct(np.linalg.norm(perp - c, axis=1), 60))
        a, b = lo + r, hi - r
        if b < a:
            a = b = (lo + hi) / 2
        return {"type": "capsule", "a": _round(c + a * d), "b": _round(c + b * d), "r": round(r, 5)}
    if kind == "capsule-across":
        x0, x1 = pct(v[:, 0], 2), pct(v[:, 0], 98)
        y = (pct(v[:, 1], 5) + pct(v[:, 1], 95)) / 2
        z0, z1 = pct(v[:, 2], 5), pct(v[:, 2], 95)
        r = (z1 - z0) / 2
        a, b = x0 + r, x1 - r
        if b < a:
            a = b = (x0 + x1) / 2
        zc = (z0 + z1) / 2
        return {"type": "capsule", "a": _round(np.array([a, y, zc]) - head), "b": _round(np.array([b, y, zc]) - head), "r": round(float(r), 5)}
    if kind == "capsule-up":
        xc = (pct(v[:, 0], 2) + pct(v[:, 0], 98)) / 2
        zc = (pct(v[:, 2], 2) + pct(v[:, 2], 98)) / 2
        r = max(pct(v[:, 0], 98) - pct(v[:, 0], 2), pct(v[:, 2], 98) - pct(v[:, 2], 2)) / 2 * 0.95
        y0, y1 = pct(v[:, 1], 2) + r, v[:, 1].max() - r
        if y1 < y0:
            y0 = y1 = (y0 + y1) / 2
        return {"type": "capsule", "a": _round(np.array([xc, y0, zc]) - head), "b": _round(np.array([xc, y1, zc]) - head), "r": round(float(r), 5)}
    # box: square to the floor, along the foot
    fwd = _unit(d * [1, 0, 1])
    side = np.cross(Y, fwd)
    m = np.stack([side, Y, fwd], 1)  # columns: the box's x, y, z
    local = v @ m
    lo = np.array([pct(local[:, 0], 1), local[:, 1].min(), pct(local[:, 2], 0.5)])
    hi = np.array([pct(local[:, 0], 99), pct(local[:, 1], 99), local[:, 2].max()])
    centre = m @ ((lo + hi) / 2)
    return {"type": "box", "center": _round(centre - head), "rotation": _round(_quat(m)), "half": _round((hi - lo) / 2)}


def _joint(p: dict, at: np.ndarray, d: np.ndarray, d_parent: np.ndarray) -> dict:
    """Jolt SwingTwistConstraint settings (world space, rest pose) for the joint to the parent."""
    j = p["joint"]
    name = p["name"]
    outward = X if name.endswith(".L") else -X if name.endswith(".R") else None
    f = _square(X, d)  # flex axis
    a = np.cross(d, f)  # abduct axis (Jolt's normal axis: twist x plane)

    def rng(key: str) -> tuple[float, float]:
        lo, hi = (float(x) for x in j.get(key, (0, 0)))
        if lo > 0 or hi < 0:
            raise RagdollError(f"{TABLE}: {name}: {key} {[lo, hi]} must include 0 (the rest pose)")
        return lo, hi

    def signed(key: str, s: float) -> tuple[float, float]:
        lo, hi = rng(key)
        if outward is None and lo != -hi:
            raise RagdollError(f"{TABLE}: {name}: {key} must be symmetric for a part in the middle")
        return tuple(sorted((s * lo, s * hi)))

    def sign_of(moved: np.ndarray) -> float:
        return 1.0 if outward is None or np.dot(moved, outward) >= 0 else -1.0

    def half(lo: float, hi: float) -> float:
        return math.radians(max((hi - lo) / 2, 1.0))  # never quite locked

    out: dict = {"position": _round(at)}
    if "bend" in j:
        # a hinge: Jolt's twist is the bend, square to both bones; the swings stay small
        beta = math.degrees(math.acos(np.clip(np.dot(d, d_parent), -1, 1)))
        if beta < MIN_HINGE_REST:
            raise RagdollError(f"{TABLE}: {name}: bent only {beta:.1f} degrees in the rest pose, can't tell which way it bends")
        n = _unit(np.cross(d_parent, d))  # turning about it bends further
        s = 1.0
        if np.dot(n, X) < 0:
            n, s = -n, -1.0
        b0, b1 = (float(x) for x in j["bend"])
        tw = sorted((s * (b0 - beta), s * (b1 - beta)))
        if not tw[0] <= 0 <= tw[1]:
            raise RagdollError(f"{TABLE}: {name}: bend {[b0, b1]} must include the rest pose's {beta:.0f} degrees")
        t_lo, t_hi = rng("twist")
        a_lo, a_hi = rng("abduct")
        out |= {
            "twist1": _round(n), "plane1": _round(d), "twist2": _round(n), "plane2": _round(d),
            "twistMin": round(math.radians(tw[0]), 5), "twistMax": round(math.radians(tw[1]), 5),
            "planeHalfCone": round(half(t_lo, t_hi), 5), "normalHalfCone": round(half(a_lo, a_hi), 5),
            "restBend": round(beta, 2),
            # turning about it by (bend - restBend) bends the joint to `bend` (degrees from straight)
            "axes": {"bend": _round(s * n)},
        }
        return out
    # a ball joint: twist about the bone, a cone of swings round the middle of the flex and abduct ranges
    s_abd = sign_of(_rotate(d, a, 1) - d)
    front = _square(Z, d) if abs(np.dot(Z, d)) < 0.95 else f  # what twisting outward turns outward
    s_tw = sign_of(_rotate(front, d, 1) - front)
    f_lo, f_hi = rng("flex")
    a_lo, a_hi = signed("abduct", s_abd)
    t_lo, t_hi = signed("twist", s_tw)
    c_f, c_a = (f_lo + f_hi) / 2, (a_lo + a_hi) / 2
    h_f, h_a = max((f_hi - f_lo) / 2, 1.0), max((a_hi - a_lo) / 2, 1.0)
    inside = (c_f / h_f) ** 2 + (c_a / h_a) ** 2
    if inside > 1:
        raise RagdollError(f"{TABLE}: {name}: the rest pose is outside the swing cone (flex and abduct ranges too lopsided)")

    def centre(v: np.ndarray) -> np.ndarray:  # the cone's middle: the child turned by the ranges' midpoints
        return _rotate(_rotate(v, f, c_f), a, c_a)

    out |= {
        "twist1": _round(centre(d)), "plane1": _round(centre(f)), "twist2": _round(d), "plane2": _round(f),
        "twistMin": round(math.radians(t_lo), 5), "twistMax": round(math.radians(t_hi), 5),
        "planeHalfCone": round(math.radians(h_f), 5), "normalHalfCone": round(math.radians(h_a), 5),
        # the body terms as axes (rest pose, character frame): turning the child about one by +x
        # degrees moves it by +x of that term (flex, abduct away from the middle, twist outward)
        "axes": {"flex": _round(f), "abduct": _round(s_abd * a), "twist": _round(s_tw * d)},
    }
    return out
