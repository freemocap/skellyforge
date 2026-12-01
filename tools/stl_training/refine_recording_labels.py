"""Second-stage camera fits from the immutable shared-pose dataset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tomllib
import cv2
import numpy as np
from build_recording_labels import camera_values,prepare_mask,write_json
from camera_refinement import refine_camera_pose


def refine_one(args):
    root,ci,fi=Path(args[0]),args[1],args[2]
    cv2.setNumThreads(1)
    source=root/'datasets/automatic-geometry-v001'
    with np.load(source/'labels.npz') as archive:labels={k:archive[k] for k in archive.files}
    with np.load(source/'geometry.npz') as archive:geometry={k:archive[k] for k in archive.files}
    camera=str(labels['camera_ids'][ci]);frame=int(labels['frame_indices'][fi])
    image=cv2.imread(str(root/'datasets/registered-baseline-v001'/f'{camera}-{frame}.png'))
    background=cv2.imread(str(source/f'background-{camera}.png'))
    view=prepare_mask(image,None,background)
    if view is None:raise ValueError('Previously eligible image has no mask')
    calibration=tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    view['camera']=camera_values(calibration[camera])
    shared_pose=labels['object_to_world_mm'][fi]
    pose,xy,evidence=refine_camera_pose(geometry['vertices'],geometry['faces'],geometry['feature_positions_mm'],
                                      shared_pose,view,labels['label_valid'][ci,fi])
    np.testing.assert_allclose(evidence['before_iou'],labels['view_iou'][ci,fi],atol=1e-12)
    return ci,fi,pose,xy,{'camera_id':camera,'frame_index':frame,**evidence}


def main(root,output):
    if 'worktrees' in [v.lower() for v in output.resolve().parts] or any((p/'.git').exists() for p in [output.resolve(),*output.resolve().parents]):
        raise ValueError('Labels must live outside worktrees')
    output.mkdir(parents=True,exist_ok=False)
    source=root/'datasets/automatic-geometry-v001'
    with np.load(source/'labels.npz') as archive:labels={k:archive[k] for k in archive.files}
    split=json.loads((source/'split-policy.json').read_text())
    xy=labels['keypoint_xy'].copy()
    shape=labels['label_valid'].shape[:2]
    camera_poses=np.broadcast_to(labels['object_to_world_mm'][None],(*shape,4,4)).copy()
    scores=labels['view_iou'].copy()
    tasks=[(str(root),ci,fi) for ci in range(shape[0]) for fi in range(shape[1])
           if int(labels['frame_indices'][fi]) in split['training_frames'] and labels['label_valid'][ci,fi].any()]
    evidence=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ci,fi,pose,points,report in pool.map(refine_one,tasks):
            # Only eligible training images change; all evaluation coordinates stay exact.
            camera_poses[ci,fi]=pose;xy[ci,fi]=points;scores[ci,fi]=report['after_iou']
            evidence.append(report);print(json.dumps(report),flush=True)
            write_json(output/'progress.json',{'completed':len(evidence),'total':len(tasks),'evidence':evidence})
    np.savez_compressed(output/'refined-labels.npz',keypoint_xy=xy,label_valid=labels['label_valid'],
                        camera_ids=labels['camera_ids'],frame_indices=labels['frame_indices'],
                        feature_names=labels['feature_names'],feature_positions_mm=labels['feature_positions_mm'],
                        shared_object_to_world_mm=labels['object_to_world_mm'],
                        camera_specific_object_to_world_mm=camera_poses,view_iou=scores)
    write_json(output/'refinement-report.json',{'shared_dataset':'automatic-geometry-v001',
                'shared_manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
                'pose_semantics':'camera-specific image corrections; not a single world trajectory',
                'evaluation_labels':'unchanged','validity_mask':'unchanged',
                'policy':{'rotation_component_bound_radians':.20,'translation_component_bound_mm':4.,'maximum_projection_shift_pixels':12.,'preserve_original_label_support':True},
                'attempted_images':len(tasks),'improved_images':sum(r['accepted'] for r in evidence),'images':evidence})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.project,a.output)
