#!/usr/bin/env python3
"""Assemble the GameTiger 3D-printed case STLs + beveled tactile buttons + LCD screen
into public/models/gametiger.glb with smooth crease-split normals and distinct black
PBR materials for case, 3D-printed buttons, tactile caps, and LCD.

Coordinate frame (metres, Y-up, resting flat on the desk):
  - X: left (-X) to right (+X) across the handheld width (~90 mm)
  - Y: bottom of back case (0) to outer front face (+17.5 mm), screen facing +Y
  - Z: top edge (-Z, Reset/Boot) to bottom edge (+Z, below D-pad) (~108 mm)
"""
from __future__ import annotations

import os
import sys
import numpy as np
import trimesh

SRC_DIR = sys.argv[1] if len(sys.argv) > 1 else (
    "/Users/codetiger/.gemini/antigravity-cli/brain/7cea4e40-4d13-499c-bdee-fb4bf9214497/scratch/GameTiger/Case"
)
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "public/models/gametiger.glb"

MM = 0.001
TOTAL_H = 17.5  # assembled case thickness in mm


def compute_creased_normals(mesh: trimesh.Trimesh, angle_deg: float = 40.0) -> trimesh.Trimesh:
    """Split vertices only across sharp edges (> angle_deg) and average area-weighted
    face normals across smooth fillets/curves so rounded corners look silky smooth
    while 90-degree edges remain crisp."""
    verts = mesh.vertices
    faces = mesh.faces
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cross, axis=1, keepdims=True)
    fn = np.divide(cross, np.maximum(areas, 1e-12))
    cos_thresh = np.cos(np.deg2rad(angle_deg))

    # Map original vertex index -> list of incident face indices
    incident: list[list[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(faces):
        incident[a].append(fi)
        incident[b].append(fi)
        incident[c].append(fi)

    # For each face corner, accumulate area-weighted normals of incident faces within angle_deg
    out_verts = np.empty((len(faces) * 3, 3), dtype=np.float32)
    out_norms = np.empty((len(faces) * 3, 3), dtype=np.float32)
    out_faces = np.arange(len(faces) * 3, dtype=np.int32).reshape(-1, 3)

    idx = 0
    for fi in range(len(faces)):
        n_ref = fn[fi]
        for vi in faces[fi]:
            acc = np.zeros(3, dtype=np.float64)
            for fj in incident[vi]:
                if float(np.dot(n_ref, fn[fj])) >= cos_thresh:
                    acc += cross[fj]
            length = np.linalg.norm(acc)
            out_verts[idx] = verts[vi]
            out_norms[idx] = (acc / length) if length > 1e-12 else n_ref
            idx += 1

    # Deduplicate identical (position, quantized normal) corners to keep GLB compact
    key = np.hstack([
        np.round(out_verts * 1e5).astype(np.int64),
        np.round(out_norms * 200).astype(np.int64),
    ])
    _, unique_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    new_verts = out_verts[unique_idx]
    new_norms = out_norms[unique_idx]
    # Re-normalize
    nl = np.linalg.norm(new_norms, axis=1, keepdims=True)
    new_norms = np.divide(new_norms, np.maximum(nl, 1e-12))
    new_faces = inv.reshape(-1, 3).astype(np.int32)

    out = trimesh.Trimesh(vertices=new_verts, faces=new_faces, vertex_normals=new_norms, process=False)
    return out


def load_stl(name: str) -> trimesh.Trimesh:
    m = trimesh.load(os.path.join(SRC_DIR, name), force="mesh")
    m.merge_vertices(digits_vertex=3)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    return m


def make_pla_material(name: str, rgba: list[int], roughness: float = 0.65, metallic: float = 0.02):
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=rgba,
        roughnessFactor=roughness,
        metallicFactor=metallic,
    )


def stl_front_to_yup(verts: np.ndarray, mid_xy: np.ndarray, z_min: float) -> np.ndarray:
    v = verts.copy()
    x_c = v[:, 0] - mid_xy[0]
    y_c = v[:, 1] - mid_xy[1]
    z_c = v[:, 2] - z_min
    out = np.empty_like(v)
    out[:, 0] = -x_c
    out[:, 1] = TOTAL_H - z_c
    out[:, 2] = -y_c
    return out * MM


def stl_back_to_yup(verts: np.ndarray, mid_xy: np.ndarray, z_min: float) -> np.ndarray:
    v = verts.copy()
    x_c = v[:, 0] - mid_xy[0]
    y_c = v[:, 1] - mid_xy[1]
    z_c = v[:, 2] - z_min
    out = np.empty_like(v)
    out[:, 0] = x_c
    out[:, 1] = z_c
    out[:, 2] = -y_c
    return out * MM


def center_button_stl(mesh: trimesh.Trimesh, target_x_mm: float, target_z_mm: float, top_y_mm: float) -> trimesh.Trimesh:
    m = mesh.copy()
    v = m.vertices.copy()
    b0, b1 = m.bounds
    mid = (b0 + b1) / 2.0
    x_c = v[:, 0] - mid[0]
    y_c = v[:, 1] - mid[1]
    z_from_top = v[:, 2] - b1[2]
    out = np.empty_like(v)
    out[:, 0] = x_c + target_x_mm
    out[:, 1] = top_y_mm + z_from_top
    out[:, 2] = -y_c + target_z_mm
    m.vertices = out * MM
    return compute_creased_normals(m, 42.0)


def make_beveled_tactile_button(x_mm: float, z_mm: float, r_mm: float = 3.25, h_mm: float = 3.2,
                                top_y_mm: float = TOTAL_H + 1.4, sections: int = 24) -> trimesh.Trimesh:
    """Smooth beveled round tactile switch cap (revolved profile) so rim highlights read clearly."""
    bevel = 0.55
    # Profile in (radius, y) from bottom to top center
    profile = np.array([
        [0.001, top_y_mm - h_mm],
        [r_mm, top_y_mm - h_mm],
        [r_mm, top_y_mm - bevel],
        [r_mm - bevel * 0.45, top_y_mm - bevel * 0.25],
        [r_mm - bevel, top_y_mm],
        [0.001, top_y_mm],
    ], dtype=np.float64) * MM

    angles = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    verts = []
    for r, y in profile:
        for a in angles:
            verts.append([x_mm * MM + r * np.cos(a), y, z_mm * MM + r * np.sin(a)])
    verts = np.array(verts, dtype=np.float64)

    faces = []
    n_rings = len(profile)
    for ring in range(n_rings - 1):
        base0 = ring * sections
        base1 = (ring + 1) * sections
        for s in range(sections):
            sn = (s + 1) % sections
            a, b = base0 + s, base0 + sn
            c, d = base1 + sn, base1 + s
            faces.append([a, c, b])
            faces.append([a, d, c])

    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int32), process=False)
    m.merge_vertices(digits_vertex=5)
    m.update_faces(m.nondegenerate_faces())
    return compute_creased_normals(m, 55.0)


def make_lcd_plane(cx_mm: float, cz_mm: float, w_mm: float, h_mm: float, y_mm: float) -> trimesh.Trimesh:
    hw, hh = (w_mm / 2.0) * MM, (h_mm / 2.0) * MM
    y = y_mm * MM
    cx, cz = cx_mm * MM, cz_mm * MM
    verts = np.array([
        [cx - hw, y, cz - hh],
        [cx + hw, y, cz - hh],
        [cx + hw, y, cz + hh],
        [cx - hw, y, cz + hh],
    ], dtype=np.float32)
    norms = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float32)
    faces = np.array([[0, 3, 2], [0, 2, 1]], dtype=np.int32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    mat = trimesh.visual.material.PBRMaterial(
        name="lcd_screen_mat",
        baseColorFactor=[12, 14, 18, 255],
        roughnessFactor=0.9,
        metallicFactor=0.0,
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=norms, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
    return mesh


def main():
    # Almost full black palette differentiated purely by surface roughness/finish
    mat_case_pla = make_pla_material("pla_case_black", [17, 18, 20, 255], roughness=0.70, metallic=0.02)
    mat_btn_satin = make_pla_material("pla_btn_black", [24, 26, 30, 255], roughness=0.40, metallic=0.06)
    mat_tactile_gloss = make_pla_material("tactile_cap_black", [14, 15, 18, 255], roughness=0.22, metallic=0.06)
    mat_pcb_inner = make_pla_material("pcb_obsidian", [9, 10, 12, 255], roughness=0.88, metallic=0.05)

    front = load_stl("GameTigerCaseFront.stl")
    f_mid = (front.bounds[0][:2] + front.bounds[1][:2]) / 2.0
    front.vertices = stl_front_to_yup(front.vertices, f_mid, front.bounds[0][2])
    front = compute_creased_normals(front, 42.0)
    front.visual = trimesh.visual.TextureVisuals(material=mat_case_pla)

    back = load_stl("GameTigerCaseBack.stl")
    b_mid = (back.bounds[0][:2] + back.bounds[1][:2]) / 2.0
    back.vertices = stl_back_to_yup(back.vertices, b_mid, back.bounds[0][2])
    back = compute_creased_normals(back, 42.0)
    back.visual = trimesh.visual.TextureVisuals(material=mat_case_pla)

    pcb = trimesh.creation.box(extents=[82 * MM, 1.6 * MM, 100 * MM])
    pcb.apply_translation([0.0, (TOTAL_H - 3.6) * MM, 0.0])
    pcb = compute_creased_normals(pcb, 30.0)
    pcb.visual = trimesh.visual.TextureVisuals(material=mat_pcb_inner)

    scene = trimesh.Scene()
    scene.add_geometry(front, node_name="case_front", geom_name="case_front")
    scene.add_geometry(back, node_name="case_back", geom_name="case_back")
    scene.add_geometry(pcb, node_name="pcb_plate", geom_name="pcb_plate")

    lcd = make_lcd_plane(cx_mm=-2.91, cz_mm=-19.73, w_mm=62.4, h_mm=47.0, y_mm=TOTAL_H - 1.55)
    scene.add_geometry(lcd, node_name="lcd_screen", geom_name="lcd_screen")

    btn_specs = [
        ("btn_select", "GameTigerButtonSelect.stl",  0.05,  11.97, TOTAL_H + 1.1),
        ("btn_start",  "GameTigerButtonStart.stl",  11.11,  11.97, TOTAL_H + 1.1),
        ("btn_reset",  "GameTigerButtonReset.stl", -28.83, -48.22, TOTAL_H + 1.0),
        ("btn_boot",   "GameTigerButtonBoot.stl",   28.54, -48.22, TOTAL_H + 1.0),
    ]
    for node_name, stl_name, x_mm, z_mm, top_y in btn_specs:
        bm = center_button_stl(load_stl(stl_name), x_mm, z_mm, top_y)
        bm.visual = trimesh.visual.TextureVisuals(material=mat_btn_satin)
        scene.add_geometry(bm, node_name=node_name, geom_name=node_name)

    pwr = load_stl("GameTigerButtonPower.stl")
    pb0, pb1 = pwr.bounds
    pm = (pb0 + pb1) / 2.0
    pv = pwr.vertices - pm
    p_out = np.empty_like(pv)
    p_out[:, 0] = -pv[:, 2] - 45.2
    p_out[:, 1] = pv[:, 0] + (TOTAL_H * 0.52)
    p_out[:, 2] = pv[:, 1] - 10.0
    pwr.vertices = p_out * MM
    pwr.faces = pwr.faces[:, [0, 2, 1]]
    pwr = compute_creased_normals(pwr, 42.0)
    pwr.visual = trimesh.visual.TextureVisuals(material=mat_btn_satin)
    scene.add_geometry(pwr, node_name="btn_power", geom_name="btn_power")

    tactile_specs = [
        ("btn_up",    -17.24, 15.01),
        ("btn_down",  -17.30, 41.72),
        ("btn_left",  -28.47, 28.38),
        ("btn_right",  -5.99, 28.38),
        ("btn_a",      28.60, 20.15),
        ("btn_b",      20.63, 36.08),
    ]
    for node_name, x_mm, z_mm in tactile_specs:
        tm = make_beveled_tactile_button(x_mm, z_mm)
        tm.visual = trimesh.visual.TextureVisuals(material=mat_tactile_gloss)
        scene.add_geometry(tm, node_name=node_name, geom_name=node_name)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    glb_bytes = scene.export(file_type="glb")
    with open(OUT_PATH, "wb") as f:
        f.write(glb_bytes)

    total_tris = sum(len(g.faces) for g in scene.geometry.values())
    print(f"Wrote {OUT_PATH}: {len(glb_bytes)/1024:.1f} KB, {total_tris} triangles across {len(scene.geometry)} parts")


if __name__ == "__main__":
    main()
