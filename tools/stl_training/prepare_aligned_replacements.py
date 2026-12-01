"""Bind each replacement pose to its exact source image and camera."""
import argparse
import json
from pathlib import Path
import tomllib
import cv2
import numpy as np
from build_recording_labels import camera_values, write_json
from prepare_pose_comparison import fit_keypoint_pose


def prepare(root, inputs, output):
    output.mkdir(parents=True, exist_ok=False)
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as z:
        features=z['feature_positions_mm'].copy(); names=z['feature_names'].copy()
    calibration=tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    manifest=json.loads((inputs/'input-manifest.json').read_text())
    z=np.load(inputs/'input-labels.npz')
    np.testing.assert_array_equal(names,z['feature_names'])
    records=[];poses=[]
    for i,row in enumerate(manifest['images']):
        if row['split']!='training' or not z['label_valid'][i].any():continue
        camera_id=row['id'].split('-')[0]; camera=camera_values(calibration[camera_id])
        scale,left,top=z['image_transforms'][i]
        xy=(z['keypoint_xy'][i]-[left,top])/scale
        prediction=np.c_[xy,z['label_valid'][i].astype(float)]
        pose,evidence=fit_keypoint_pose(features,prediction,camera)
        if pose is None:raise ValueError(f'Cannot fit frozen training image {row["id"]}: {evidence}')
        projected=cv2.projectPoints(features,cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],camera['matrix'],camera['distortions'])[0].reshape(-1,2)
        error=float(np.linalg.norm(projected[z['label_valid'][i]]-xy[z['label_valid'][i]],axis=1).mean())
        records.append({**row,'camera_id':camera_id,'frame_index':int(row['id'].split('-')[-1]),
            'source_image':str(inputs/'images'/(row['id']+'.png')),'transform':[float(scale),float(left),float(top)],
            'pose_source':'Frozen two-stage refined geometry labels; rigid PnP fit',
            'fit_error_native_pixels':error,'purpose':'training_candidate'})
        poses.append(pose)
    comparison=root/'working/pose-experiment-v001/comparison-inputs'
    with np.load(comparison/'comparison-inputs.npz') as data:
        pose_lookup={str(n):data['dlc_object_to_camera_mm'][i].copy() for i,n in enumerate(data['image_ids'])}
    sequence=root/'working/challenge-inputs-v001'
    sequence_rows=json.loads((sequence/'sequence.json').read_text())['images']
    selected_frames=sorted({r['frame_index'] for r in sequence_rows})[:40]
    for row in sequence_rows:
        if row['frame_index'] not in selected_frames:continue
        pose=pose_lookup[row['id']]
        records.append({**row,'source_image':str(sequence/'images'/(row['id']+'.png')),
            'pose_source':'Best DLC checkpoint rigid fit; held-out preview only',
            'purpose':'review_only','pose_available':bool(np.isfinite(pose).all())})
        poses.append(pose)
    np.savez_compressed(output/'replacement-poses.npz',object_to_camera_mm=np.array(poses),feature_names=names)
    write_json(output/'replacement-manifest.json',{'records':records,'calibration':calibration,
        'training_inputs':str(inputs),'review_only_frames':selected_frames,
        'contract':'Same source frame and camera; no independent animation; review frames excluded from training'})
    print(json.dumps({'training_candidates':sum(r['purpose']=='training_candidate' for r in records),
                      'review_images':sum(r['purpose']=='review_only' for r in records),
                      'unavailable_review_poses':sum(not r.get('pose_available',True) for r in records)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','inputs','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();prepare(a.root,a.inputs,a.output)
