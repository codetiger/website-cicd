"""Person config files: parse, validate against the parameter space, write back.

    # yaml-language-server: $schema=../params.schema.json
    version: 1
    rig: anny                    # anny | makehuman | game_engine | mixamo | cmu_mb
    phenotype: { gender: 0.2, age: 0.6, muscle: 0.7 }
    shape: { nose-scale-horiz-incr: 0.3, measure-upperleg-height-incr: 0.2 }
    expression: { mouthSmileLeft: 0.4, mouthSmileRight: 0.4 }
    pose: { upperarm01.L: [0, 0, -60] }
    export: { expressions: morphs, influences: 4, skin: "#c58c6c", eyes: "#4a3424", ragdoll: false }

Every section is optional and sparse: a parameter left out keeps its default.
`catalog.yaml` lists all of them with their ranges.
"""
from __future__ import annotations

import dataclasses
import difflib
import re
from pathlib import Path

import yaml

from .model import RIGS
from .space import SECTIONS, ParamSpace

HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


@dataclasses.dataclass
class Export:
    expressions: str = "morphs"  # morphs: 52 morph targets, weighted by `expression`; bake: into the mesh
    influences: int = 4  # bones per vertex in the glTF (three.js reads 4; Blender 8)
    skin: str = "#c58c6c"
    eyes: str = "#4a3424"  # iris
    ragdoll: bool = False  # add a Jolt ragdoll (parts, masses, joint limits from ragdoll.yaml) to the .glb; rig mixamo
    skin_albedo: str | None = None  # path to skin base-color texture (PNG/JPEG), relative to person YAML
    skin_normal: str | None = None  # optional path to skin normal map (PNG/JPEG)
    skin_roughness: str | None = None  # optional path to skin roughness map (PNG/JPEG)
    head_delta: str | None = None  # optional path to sparse face residual delta (.npz) fitted from a 3D scan


@dataclasses.dataclass
class Outfit:
    tshirt: str | None = None  # crew-neck short-sleeve T-shirt hex colour (omit for none)
    pants: str | None = None  # full-length pants hex colour (omit for none)


EXPORT_CHOICES = {"expressions": ("morphs", "bake"), "influences": (4, 8)}


@dataclasses.dataclass
class Person:
    path: Path
    rig: str
    values: dict[str, dict]  # sparse, config units
    export: Export
    seed_text: str  # the file, for the output hash
    outfit: Outfit = dataclasses.field(default_factory=Outfit)


@dataclasses.dataclass
class Issue:
    level: str  # error | warning
    message: str
    where: str


class ConfigError(Exception):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("\n".join(f"{i.where}: {i.level}: {i.message}" for i in issues))


def _line_map(node, prefix=(), out=None) -> dict[tuple, int]:
    """(key, key, ...) -> 1-based line, for the mappings in a composed YAML document."""
    out = {} if out is None else out
    if isinstance(node, yaml.MappingNode):
        for k, v in node.value:
            path = prefix + (k.value,)
            out[path] = k.start_mark.line + 1
            _line_map(v, path, out)
    return out


def read(path: str | Path) -> tuple[str, dict, dict[tuple, int]]:
    path = Path(path)
    text = path.read_text()
    data = yaml.safe_load(text) or {}
    lines = _line_map(yaml.compose(text))
    return text, data, lines


def rig_of(data: dict) -> str:
    return data.get("rig", "anny") if isinstance(data, dict) else "anny"


def validate(path: str | Path, text: str, data: dict, lines: dict, space: ParamSpace) -> tuple[Person, list[Issue]]:
    issues: list[Issue] = []
    path = Path(path)

    def where(*keys):
        line = lines.get(tuple(keys)) or lines.get(tuple(keys[:1]))
        return f"{path}:{line}" if line else str(path)

    def error(msg, *keys):
        issues.append(Issue("error", msg, where(*keys)))

    def warn(msg, *keys):
        issues.append(Issue("warning", msg, where(*keys)))

    if not isinstance(data, dict):
        raise ConfigError([Issue("error", "expected a mapping at the top level", str(path))])
    known_top = {"version", "rig", "export", "outfit", *SECTIONS}
    for k in data:
        if k not in known_top:
            error(f"unknown key {k!r}{_hint(k, known_top)}", k)
    if data.get("version", 1) != 1:
        error("version must be 1", "version")
    rig = rig_of(data)
    if rig not in RIGS:
        error(f"unknown rig {rig!r}; one of {', '.join(RIGS)}", "rig")

    values: dict[str, dict] = {}
    for section in SECTIONS:
        items = data.get(section) or {}
        if not isinstance(items, dict):
            error(f"{section} must be a mapping of name: value", section)
            continue
        names = space.names(section)
        values[section] = {}
        for name, v in items.items():
            e = space.by_key.get((section, str(name)))
            if e is None:
                error(f"unknown {section} parameter {name!r}{_hint(str(name), names)}", section, name)
                continue
            vals = v if isinstance(v, list) else [v]
            if len(vals) != e.size or not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in vals):
                error(f"{name}: expected {'[x, y, z] numbers' if e.size > 1 else 'a number'}", section, name)
                continue
            for a in vals:
                if not e.lo <= a <= e.hi:
                    error(f"{name} = {a} is outside {e.lo:g}..{e.hi:g} ({e.doc})", section, name)
            values[section][e.name] = v

    exp = Export()
    raw = data.get("export") or {}
    if not isinstance(raw, dict):
        error("export must be a mapping", "export")
        raw = {}
    for k, v in raw.items():
        if not hasattr(exp, k):
            error(f"unknown export option {k!r}{_hint(k, Export.__dataclass_fields__)}", "export", k)
        elif k in EXPORT_CHOICES and v not in EXPORT_CHOICES[k]:
            error(f"export.{k} must be one of {EXPORT_CHOICES[k]}", "export", k)
        elif k in ("skin", "eyes") and not (isinstance(v, str) and HEX.match(v)):
            error(f'export.{k} must be a colour like "#c58c6c"', "export", k)
        elif k == "ragdoll" and not isinstance(v, bool):
            error("export.ragdoll must be true or false", "export", k)
        elif k == "ragdoll" and v and rig != "mixamo":
            error("export.ragdoll needs `rig: mixamo` (ragdoll.yaml names Mixamo bones)", "export", k)
        elif k in ("skin_albedo", "skin_normal", "skin_roughness", "head_delta"):
            if v is not None and not isinstance(v, str):
                error(f"export.{k} must be a file path string or null", "export", k)
            elif isinstance(v, str):
                tp = Path(v) if Path(v).is_absolute() else (path.parent / v)
                if not tp.is_file():
                    error(f"export.{k} file not found: {tp}", "export", k)
                else:
                    setattr(exp, k, v)
            else:
                setattr(exp, k, None)
        else:
            setattr(exp, k, v)
    if exp.skin_albedo and "skin" not in raw:
        exp.skin = "#ffffff"

    outfit = Outfit()
    raw_outfit = data.get("outfit") or {}
    if not isinstance(raw_outfit, dict):
        error("outfit must be a mapping", "outfit")
        raw_outfit = {}
    for k, v in raw_outfit.items():
        if not hasattr(outfit, k):
            error(f"unknown outfit option {k!r}{_hint(k, Outfit.__dataclass_fields__)}", "outfit", k)
        elif v is not None and not (isinstance(v, str) and HEX.match(v)):
            error(f'outfit.{k} must be a colour like "#b58246"', "outfit", k)
        else:
            setattr(outfit, k, v)

    ph = values.get("phenotype", {})
    if any(k in ph for k in ("african", "asian", "caucasian")) and sum(
        ph.get(k, 0.5) for k in ("african", "asian", "caucasian")
    ) == 0:
        warn("african, asian and caucasian are all 0: Anny treats that as an even mix", "phenotype")

    return Person(path, rig, values, exp, text, outfit), issues


def load(path: str | Path) -> Person:
    """Parse and validate a person file, loading the model for its rig. Raises ConfigError."""
    from .model import load_model

    text, data, lines = read(path)
    rig = rig_of(data)
    if rig not in RIGS:
        raise ConfigError([Issue("error", f"unknown rig {rig!r}; one of {', '.join(RIGS)}", str(path))])
    person, issues = validate(path, text, data, lines, ParamSpace(load_model(rig)))
    errors = [i for i in issues if i.level == "error"]
    if errors:
        raise ConfigError(issues)
    for i in issues:
        print(f"{i.where}: warning: {i.message}")
    return person


def dump(values: dict[str, dict], rig: str = "anny", export: Export | None = None, header: str = "") -> str:
    """A person file for the given values, e.g. the result of a fit (`ParamSpace.values`)."""
    doc: dict = {"version": 1, "rig": rig}
    for s in SECTIONS:
        if values.get(s):
            doc[s] = values[s]
    if export is not None:
        doc["export"] = dataclasses.asdict(export)
    body = yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=100)
    return f"# yaml-language-server: $schema=../params.schema.json\n{header}{body}"


def _hint(name: str, options) -> str:
    close = difflib.get_close_matches(name, list(options), n=1, cutoff=0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""
