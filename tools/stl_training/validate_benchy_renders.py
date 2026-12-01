"""Independent numerical checks on disk-backed synthetic camera labels."""
import argparse
import json
from pathlib import Path
import tomllib
import cv2
import numpy as np


def validate_prepared(root, prepared):
    """Check the final distorted, letterboxed targets against direct projection."""
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as archive:
        features=archive['feature_positions_mm']
    with np.load(prepared/'input-labels.npz') as archive:
        labels={key:archive[key] for key in archive.files}
    cameras=tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    manifest=json.loads((prepared/'input-manifest.json').read_text())
    image_size=np.asarray(manifest['image_size'])
    errors=[];counts=[]
    for index,row in enumerate(manifest['images']):
        camera=cameras[row['camera_id']];pose=labels['object_to_camera_mm'][index]
        xy=cv2.projectPoints(features,cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],
                             np.asarray(camera['matrix']),np.asarray(camera['distortions']))[0].reshape(-1,2)
        size=np.asarray(camera['size']);scale=min(image_size/size)
        expected=xy*scale+(image_size-size*scale)/2
        errors.append(float(np.max(np.abs(expected-labels['keypoint_xy'][index]))))
        valid=labels['label_valid'][index];counts.append(int(valid.sum()))
        if not np.all((labels['keypoint_xy'][index][valid]>=0)&(labels['keypoint_xy'][index][valid]<image_size)):
            raise ValueError('Synthetic supervised point outside prepared image')
    if max(errors)>.001:raise ValueError('Prepared synthetic projection mismatch')
    report={'images':len(errors),'maximum_distorted_prepared_coordinate_error':max(errors),
            'visible_points':sum(counts),'minimum_visible_points_per_image':min(counts)}
    (prepared/'validation-report.json').write_text(json.dumps(report,indent=2))
    return report


def validate(root, renders):
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as archive:
        features=archive['feature_positions_mm']
        names=archive['feature_names']
    with np.load(renders/'render-labels.npz') as archive:
        labels={key:archive[key] for key in archive.files}
    cameras=json.loads((renders/'camera-parameters.json').read_text())
    progress=json.loads((renders/'progress.json').read_text())
    if progress['status']!='completed' or progress['completed']!=progress['total']:
        raise ValueError('Incomplete render sequence')
    np.testing.assert_array_equal(labels['feature_names'],names)
    poses=labels['object_to_camera_mm']
    np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1,atol=1e-5)
    np.testing.assert_allclose(poses[:,:3,:3]@poses[:,:3,:3].transpose(0,2,1),
                               np.broadcast_to(np.eye(3),(len(poses),3,3)),atol=1e-5)
    if not np.isfinite(labels['keypoint_xy']).all():raise ValueError('Nonfinite synthetic labels')
    maximum=0.
    for index,name in enumerate(labels['image_names']):
        camera=str(name).split('-')[0]
        points=features@poses[index,:3,:3].T+poses[index,:3,3]
        projected=points@np.asarray(cameras[camera]['matrix']).T
        expected=projected[:,:2]/projected[:,2,None]*.5
        difference=np.max(np.linalg.norm(expected-labels['keypoint_xy'][index],axis=1))
        maximum=max(maximum,float(difference))
        if not (renders/(str(name)+'.png')).is_file():raise ValueError('Missing rendered image')
    if maximum>.001:raise ValueError(f'Synthetic reprojection mismatch: {maximum}')
    result={'images':len(poses),'maximum_reprojection_error_pixels':maximum,
            'visible_keypoints':int(labels['label_valid'].sum()),'rigid_transforms_valid':True}
    (renders/'validation-report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--renders',type=Path,required=True)
    args=parser.parse_args();validate(args.root,args.renders)
