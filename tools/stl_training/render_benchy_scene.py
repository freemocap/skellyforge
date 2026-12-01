"""Run inside Blender: calibrated, physically scaled Benchy scene and renders.

The camera projection is verified against the saved OpenCV intrinsics before
rendering. Blender camera local axes are converted once at the import boundary.
See Blender Camera API documentation for sensor fit and shifts [@blenderCameraProjection].
"""
import argparse
import json
from pathlib import Path
import sys
import time
import tomllib

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
import numpy as np


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    # Windows readers can briefly hold the destination without delete sharing.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def camera_matrix(row):
    vector = Vector(row['rotation'])
    rotation = Quaternion(vector.normalized(), vector.length).to_matrix() if vector.length else Matrix.Identity(3)
    result = rotation.to_4x4()
    result.translation = Vector(row['translation']) / 1000
    return result


def main(root, output, frame_count, render_count):
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.fps = 24
    scene.view_settings.view_transform = 'AgX'
    scene.world = bpy.data.worlds.new('Room illumination')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.7, .75, .85, 1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .5
    with np.load(root / 'datasets/automatic-geometry-v001/geometry.npz') as data:
        vertices = data['vertices'] / 1000
        faces = data['faces']
        features = data['feature_positions_mm'] / 1000
        feature_names = data['feature_names']
    mesh = bpy.data.meshes.new('Benchy geometry')
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    boat = bpy.data.objects.new('Yellow Benchy', mesh)
    scene.collection.objects.link(boat)
    material = bpy.data.materials.new('Yellow printed plastic')
    material.use_nodes = True
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (.92, .60, .012, 1)
    shader.inputs['Roughness'].default_value = .42
    noise = material.node_tree.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 180
    bump = material.node_tree.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .12
    bump.inputs['Distance'].default_value = .00015
    material.node_tree.links.new(noise.outputs['Fac'], bump.inputs['Height'])
    material.node_tree.links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    boat.data.materials.append(material)
    with np.load(root / 'datasets/automatic-geometry-v001/labels.npz') as labels:
        frames = labels['frame_indices']
        allowed = (~np.isin(frames, [20,60,100,140])) & ~((frames >= 540) & (frames <= 900))
        allowed &= (labels['view_iou'] >= .55).sum(axis=0) >= 2
        anchors = labels['object_to_world_mm'][allowed].copy()
        anchor_frames = frames[allowed]
    if len(anchors) < 2:
        raise ValueError('Insufficient training-only trajectory anchors')
    anchors[:, :3, 3] /= 1000
    poses = []
    for index, position in enumerate(np.linspace(0, len(anchors)-1, frame_count)):
        first = min(int(position), len(anchors)-2)
        weight = position-first
        left, right = Matrix(anchors[first]), Matrix(anchors[first+1])
        rotation = left.to_quaternion().slerp(right.to_quaternion(), weight)
        translation = left.translation.lerp(right.translation, weight)
        pose = rotation.to_matrix().to_4x4()
        pose.translation = translation
        poses.append(np.array(pose))
        boat.matrix_world = pose
        boat.rotation_mode = 'QUATERNION'
        boat.keyframe_insert(data_path='location', frame=index+1)
        boat.keyframe_insert(data_path='rotation_quaternion', frame=index+1)
    center = np.mean(np.asarray(poses)[:, :3, 3], axis=0)
    for name, offset, energy, size in [('Window light',(.5,-.4,.8),75,.7),
                                       ('Room fill',(-.6,.3,.5),40,.8),('Ceiling light',(0,.5,1),50,.6)]:
        light = bpy.data.lights.new(name, 'AREA')
        light.energy = energy
        light.shape = 'DISK'
        light.size = size
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = Vector(center) + Vector(offset)
        obj.rotation_euler = (Vector(center)-obj.location).to_track_quat('-Z','Y').to_euler()
    calibration = tomllib.loads((root / 'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    cameras = []
    for identity, row in calibration.items():
        if identity == 'metadata':
            continue
        data = bpy.data.cameras.new('Calibrated '+identity)
        obj = bpy.data.objects.new('Camera '+identity, data)
        scene.collection.objects.link(obj)
        obj.matrix_world = camera_matrix(row).inverted() @ Matrix.Diagonal((1,-1,-1,1))
        width, height = row['size']
        matrix = np.asarray(row['matrix'])
        if abs(matrix[0,0]-matrix[1,1]) > 1e-6:
            raise ValueError('This scene currently requires square calibrated pixels')
        data.sensor_fit = 'HORIZONTAL'
        data.sensor_width = 36
        data.lens = matrix[0,0] * 36 / width
        data.shift_x = (width/2 - matrix[0,2])/width
        data.shift_y = (matrix[1,2]-height/2)/width
        data.clip_start = .001
        data.clip_end = 100
        cameras.append((identity, obj, row))
    scene.frame_start = 1
    scene.frame_end = frame_count
    scene.frame_set(1)
    boat.matrix_world = Matrix(poses[0])
    scene.camera = cameras[0][1]
    scene.render.resolution_x, scene.render.resolution_y = cameras[0][2]['size']
    scene.render.resolution_percentage = 50
    bpy.context.view_layer.update()
    projection_errors = {}
    for identity, camera, row in cameras:
        scene.render.resolution_x, scene.render.resolution_y = row['size']
        scene.camera = camera
        world = features @ poses[0][:3,:3].T + poses[0][:3,3]
        extrinsic = np.array(camera_matrix(row))
        camera_points = world @ extrinsic[:3,:3].T + extrinsic[:3,3]
        projected = camera_points @ np.asarray(row['matrix']).T
        projected = projected[:,:2] / projected[:,2,None]
        actual = np.array([world_to_camera_view(scene,camera,Vector(point))[:2] for point in world])
        actual[:,1] = 1-actual[:,1]
        actual *= row['size']
        error = float(np.max(np.linalg.norm(projected-actual,axis=1)))
        if error > .01:
            raise ValueError(f'Blender/OpenCV projection mismatch {identity}: {error} pixels')
        projection_errors[identity] = error
    scene.camera = cameras[0][1]
    scene.render.resolution_x, scene.render.resolution_y = cameras[0][2]['size']
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == 'VIEW_3D':
            area.spaces.active.region_3d.view_perspective = 'CAMERA'
    bpy.ops.wm.save_as_mainfile(filepath=str(output/'benchy-calibrated.blend'))
    write_json(output/'scene-report.json', {'camera_projection_max_error_pixels':projection_errors,
        'trajectory_source_frames':anchor_frames.tolist(), 'frame_count':frame_count,
        'render_scale':.5,'units':'Blender metres; durable pose labels millimetres',
        'camera_projection':'Undistorted pinhole; apply stored distortion during image preparation',
        'render_engine':'Cycles CPU, 16 samples, 4 threads', 'mesh_extent_mm':(np.ptp(vertices,axis=0)*1000).tolist()})
    write_json(output/'camera-parameters.json',{identity:row for identity,_,row in cameras})
    np.savez_compressed(output/'trajectory-labels.npz',object_to_world_m=np.array(poses),
                        frame_times_seconds=np.arange(frame_count)/24,feature_positions_mm=features*1000,
                        feature_names=feature_names)
    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    values = []
    visibility = []
    ids = []
    all_poses = []
    started = time.monotonic()
    total = min(render_count,frame_count)*len(cameras)
    for frame in range(min(render_count,frame_count)):
        scene.frame_set(frame+1)
        boat.matrix_world = Matrix(poses[frame])
        shader.inputs['Roughness'].default_value = .35+.15*(frame/max(frame_count-1,1))
        scene.view_settings.exposure = .15*np.sin(frame*.3)
        bpy.context.view_layer.update()
        for identity,camera,row in cameras:
            scene.camera = camera
            scene.render.resolution_x,scene.render.resolution_y = row['size']
            name = f'{identity}-synthetic-{frame:04d}'
            scene.render.filepath = str(output/(name+'.png'))
            bpy.ops.render.render(write_still=True)
            object_camera = np.array(camera_matrix(row)) @ poses[frame]
            camera_points = features @ object_camera[:3,:3].T + object_camera[:3,3]
            projected = camera_points @ np.asarray(row['matrix']).T
            xy = projected[:,:2]/projected[:,2,None] * .5
            camera_local = Matrix(poses[frame]).inverted() @ camera.matrix_world.translation
            visible = []
            for point in features:
                direction = Vector(point)-camera_local
                hit = tree.ray_cast(camera_local,direction.normalized(),direction.length+.002)
                visible.append(hit[0] is not None and abs(hit[3]-direction.length)<.001)
            valid = np.array(visible) & (camera_points[:,2]>0) & (xy>=0).all(axis=1) & (xy<np.array(row['size'])*.5).all(axis=1)
            values.append(xy);visibility.append(valid);ids.append(name)
            stored = object_camera.copy();stored[:3,3]*=1000;all_poses.append(stored)
            np.savez_compressed(output/'render-labels.npz',image_names=np.array(ids),keypoint_xy=np.array(values),
                label_valid=np.array(visibility),feature_names=feature_names,object_to_camera_mm=np.array(all_poses))
            write_json(output/'progress.json',{'status':'rendering','completed':len(ids),'total':total,
                'elapsed_seconds':time.monotonic()-started,'latest_image':name+'.png'})
    write_json(output/'progress.json',{'status':'completed','completed':len(ids),'total':total,
        'elapsed_seconds':time.monotonic()-started,'latest_image':ids[-1]+'.png' if ids else None})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=48)
    parser.add_argument('--render-count',type=int,default=1)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    main(args.root,args.output,args.frames,args.render_count)
