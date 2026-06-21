import argparse
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_vec3(text, default):
    if text is None:
        return default
    values = [float(v) for v in text.split(",")]
    if len(values) != 3:
        raise ValueError(f"Expected three comma-separated values, got: {text}")
    return tuple(values)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_asset(path):
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        try:
            bpy.ops.wm.obj_import(filepath=path)
        except Exception:
            bpy.ops.preferences.addon_enable(module="io_scene_obj")
            bpy.ops.import_scene.obj(filepath=path)
    elif ext == ".ply":
        try:
            bpy.ops.import_mesh.ply(filepath=path)
        except Exception:
            try:
                bpy.ops.preferences.addon_enable(module="io_mesh_ply")
                bpy.ops.import_mesh.ply(filepath=path)
            except Exception:
                bpy.ops.wm.ply_import(filepath=path)
    elif ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        raise ValueError(f"Unsupported asset format: {path}")
    return list(bpy.context.selected_objects)


def place_objects(objects, location, scale, rotation_z):
    for obj in objects:
        obj.location += Vector(location)
        obj.scale = (obj.scale.x * scale, obj.scale.y * scale, obj.scale.z * scale)
        obj.rotation_euler.z += math.radians(rotation_z)


def add_camera(frames, radius=5.0, height=2.0):
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0.7))
    target = bpy.context.object

    bpy.ops.object.camera_add(location=(radius, 0, height), rotation=(math.radians(68), 0, math.radians(90)))
    camera = bpy.context.object
    bpy.context.scene.camera = camera

    constraint = camera.constraints.new(type="TRACK_TO")
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"
    constraint.target = target

    for frame in range(1, frames + 1):
        angle = 2 * math.pi * (frame - 1) / frames
        camera.location = (radius * math.cos(angle), radius * math.sin(angle), height)
        camera.keyframe_insert(data_path="location", frame=frame)


def add_lighting():
    bpy.ops.object.light_add(type="AREA", location=(0, -3, 5))
    light = bpy.context.object
    light.name = "Key_Area_Light"
    light.data.energy = 700
    light.data.size = 5


def set_render(output_dir, frames, resolution):
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = frames
    scene.render.resolution_x = resolution[0]
    scene.render.resolution_y = resolution[1]
    scene.render.fps = 24
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.filepath = os.path.join(output_dir, "fusion_walkthrough.mp4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--background", required=True)
    parser.add_argument("--object-a", required=True)
    parser.add_argument("--object-b", required=True)
    parser.add_argument("--object-c", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--resolution", default="1280,720")
    parser.add_argument("--background-scale", type=float, default=1.0)
    parser.add_argument("--object-a-loc", default="-0.8,0.2,0.1")
    parser.add_argument("--object-b-loc", default="0.0,-0.4,0.1")
    parser.add_argument("--object-c-loc", default="0.8,0.2,0.1")
    parser.add_argument("--object-a-scale", type=float, default=0.35)
    parser.add_argument("--object-b-scale", type=float, default=0.35)
    parser.add_argument("--object-c-scale", type=float, default=0.35)
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    args = parser.parse_args(argv)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    resolution = tuple(int(v) for v in args.resolution.split(","))

    clear_scene()

    bg = import_asset(args.background)
    place_objects(bg, (0, 0, 0), args.background_scale, 0)

    obj_a = import_asset(args.object_a)
    place_objects(obj_a, parse_vec3(args.object_a_loc, (-0.8, 0.2, 0.1)), args.object_a_scale, 0)

    obj_b = import_asset(args.object_b)
    place_objects(obj_b, parse_vec3(args.object_b_loc, (0.0, -0.4, 0.1)), args.object_b_scale, 0)

    obj_c = import_asset(args.object_c)
    place_objects(obj_c, parse_vec3(args.object_c_loc, (0.8, 0.2, 0.1)), args.object_c_scale, 0)

    add_lighting()
    add_camera(args.frames)
    set_render(str(output), args.frames, resolution)

    bpy.ops.wm.save_as_mainfile(filepath=str(output / "fusion_scene.blend"))
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()

