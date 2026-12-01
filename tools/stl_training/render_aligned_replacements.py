"""Blender render of fitted poses at their original camera/frame identities."""
import argparse
import json
from pathlib import Path
import sys
import time
import bpy
import numpy as np
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_benchy_scene import write_json


def render(scene_path, inputs):
    bpy.ops.wm.open_mainfile(filepath=str(scene_path))
    scene=bpy.context.scene
    scene.cycles.device='CPU';scene.render.threads=4
    boat=bpy.data.objects['Yellow Benchy'];boat.animation_data_clear()
    manifest=json.loads((inputs/'replacement-manifest.json').read_text())
    poses=np.load(inputs/'replacement-poses.npz')['object_to_camera_mm']
    output=inputs/'renders';output.mkdir(exist_ok=True)
    order=sorted(range(len(poses)),key=lambda i:manifest['records'][i]['purpose']!='review_only')
    started=time.monotonic();completed=0
    for index in order:
        row=manifest['records'][index];pose=poses[index].copy()
        if np.isfinite(pose).all():
            camera=bpy.data.objects['Camera '+row['camera_id']]
            calibration=manifest['calibration'][row['camera_id']]
            scene.camera=camera
            scene.render.resolution_x,scene.render.resolution_y=calibration['size']
            scene.render.resolution_percentage=50
            pose[:3,3]/=1000
            boat.matrix_world=camera.matrix_world @ Matrix.Diagonal((1,-1,-1,1)) @ Matrix(pose)
            bpy.context.view_layer.update()
            # Independently verify the camera's projection at the rendered object origin.
            pixel=np.array(world_to_camera_view(scene,camera,boat.matrix_world.translation)[:2])
            pixel[1]=1-pixel[1];pixel*=calibration['size']
            expected=np.asarray(calibration['matrix'])@pose[:3,3];expected=expected[:2]/expected[2]
            if np.linalg.norm(pixel-expected)>.01:raise ValueError('Camera projection mismatch')
            scene.render.filepath=str(output/(row['id']+'.png'))
            if not Path(scene.render.filepath).is_file():
                bpy.ops.render.render(write_still=True)
        completed+=1
        write_json(inputs/'progress.json',{'status':'rendering','completed':completed,'total':len(poses),
            'latest_image':row['id'],'elapsed_seconds':time.monotonic()-started})
    bpy.ops.wm.save_as_mainfile(filepath=str(inputs/'aligned-replacements.blend'))
    write_json(inputs/'progress.json',{'status':'completed','completed':completed,'total':len(poses),
        'elapsed_seconds':time.monotonic()-started})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);render(a.scene,a.inputs)
