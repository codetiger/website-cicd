"""Convert a Mixamo animated .fbx to a clean, animation-free rigged .glb in rest pose.

Strips all actions/animations, resets pose bones to rest pose, attaches the clean
albedo texture (matte Pixar PBR), and exports a glTF 2.0 .glb with zero animations.

Run:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python human/scripts/fbx_to_glb_static_rig.py -- \
        human/harishankar/pixar_tpose/animated.fbx \
        human/harishankar/pixar_tpose/harishankar_mixamo.glb \
        human/harishankar/pixar_tpose/albedo.jpg
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import bpy


def _parse_args() -> tuple[Path, Path, Path | None]:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    if len(argv) < 2:
        raise SystemExit("Usage: blender --background --python fbx_to_glb_static_rig.py -- <in.fbx> <out.glb> [albedo.jpg]")
    src = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    albedo = Path(argv[2]).resolve() if len(argv) > 2 else None
    return src, out, albedo


def main() -> None:
    t0 = time.time()
    src, out, albedo = _parse_args()
    out.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(src), automatic_bone_orientation=False)

    # 1. Strip all animations, reset pose to rest pose, and normalise Armature scale to 1.0 (real metres)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act, do_unlink=True)
    arm = None
    for o in bpy.context.scene.objects:
        if o.animation_data:
            o.animation_data_clear()
        if o.type == "ARMATURE":
            arm = o
            for pb in o.pose.bones:
                pb.location = (0.0, 0.0, 0.0)
                pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                pb.rotation_euler = (0.0, 0.0, 0.0)
                pb.scale = (1.0, 1.0, 1.0)
            print(f"Armature {o.name}: {len(o.data.bones)} bones, raw scale={[round(x, 4) for x in o.scale]}")

    # Mixamo treats OBJ metres as centimetres (so 1.72 m -> 0.0172 m on FBX import).
    # Scale the root armature to ~1.72 m and apply transforms so glTF exports clean identity scale!
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if arm is not None and meshes:
        import mathutils
        bpy.context.view_layer.update()
        bb = [meshes[0].matrix_world @ mathutils.Vector(c) for c in meshes[0].bound_box]
        cur_h = max(v.z for v in bb) - min(v.z for v in bb)
        if cur_h > 1e-6 and abs(cur_h - 1.72) > 0.05:
            fac = 1.72 / cur_h
            arm.scale = (arm.scale.x * fac, arm.scale.y * fac, arm.scale.z * fac)
            bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.context.view_layer.update()
        bb2 = [meshes[0].matrix_world @ mathutils.Vector(c) for c in meshes[0].bound_box]
        print(f"Normalized height: {max(v.z for v in bb2) - min(v.z for v in bb2):.3f} m")

    # 2. Clean up material & ensure albedo.jpg is wired with matte Pixar PBR (Metallic=0, Roughness=0.65)
    for m in meshes:
        print(f"Mesh {m.name}: {len(m.data.vertices)} verts, {len(m.data.polygons)} polys, vgroups={len(m.vertex_groups)}")
        if albedo and albedo.is_file():
            img = bpy.data.images.load(str(albedo), check_existing=True)
            img.colorspace_settings.name = "sRGB"
            mat = bpy.data.materials.new(name="HarishankarPixarMat")
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            bsdf.inputs["Metallic"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = 0.65
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            m.data.materials.clear()
            m.data.materials.append(mat)

    # 3. Export clean rigged GLB with NO animations
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_animations=False,
        export_skins=True,
        export_all_influences=False,
        export_image_format="JPEG",
        export_jpeg_quality=92,
    )
    print(f"Exported animation-free rigged GLB: {out} ({out.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
