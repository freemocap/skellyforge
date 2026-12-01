"""Prepare identical single-camera evaluation frames and fit DLC correspondences."""
import argparse
import json
from pathlib import Path
import time
import tomllib
import cv2
import numpy as np
from build_recording_labels import camera_values,prepare_mask,write_json
from per_image_pose_dataset import crop_transform


def fit_keypoint_pose(features,predictions,camera):
    valid=np.isfinite(predictions).all(-1)&(predictions[:,2]>=.6)
    if valid.sum()<6:return None,{'reason':'fewer_than_six_confident_keypoints','confident_points':int(valid.sum())}
    cv2.setRNGSeed(20261104)
    ok,rotation,translation,inliers=cv2.solvePnPRansac(features[valid],predictions[valid,:2],
        camera['matrix'],camera['distortions'],iterationsCount=100,reprojectionError=6.,confidence=.99,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers)<6:return None,{'reason':'insufficient_pnp_inliers'}
    ids=inliers.ravel()
    rotation,translation=cv2.solvePnPRefineLM(features[valid][ids],predictions[valid,:2][ids],camera['matrix'],camera['distortions'],rotation,translation)
    pose=np.eye(4);pose[:3,:3]=cv2.Rodrigues(rotation)[0];pose[:3,3]=translation.ravel()
    if (features@pose[:3,:3].T+pose[:3,3])[:,2].min()<=0:return None,{'reason':'behind_camera'}
    return pose,{'reason':'solved','confident_points':int(valid.sum()),'inliers':len(inliers)}


def main(root,output,dlc):
    cv2.setNumThreads(1);output.mkdir(parents=True,exist_ok=False)
    for folder in ['images','native-images','masks']:(output/folder).mkdir()
    source=root/'datasets/per-image-pose-v001'
    report=json.loads((source/'dataset-report.json').read_text())
    with np.load(source/'pose-labels.npz') as a:reference={str(n):a['object_to_camera_mm'][i] for i,n in enumerate(a['image_ids'])}
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as a:features=a['feature_positions_mm'].copy()
    with np.load(dlc) as a:
        predictions={Path(str(n)).stem:a['keypoint_values'][i].copy() for i,n in enumerate(a['image_names'])}
    sequence=json.loads((root/'working/challenge-inputs-v001/sequence.json').read_text())['images']
    dev_manifest=json.loads((root/'datasets/bootstrap-round-03-inputs-v001/input-manifest.json').read_text())['images']
    with np.load(root/'datasets/bootstrap-round-03-inputs-v001/input-labels.npz') as a:
        dev_transforms={r['id']:a['image_transforms'][i].copy() for i,r in enumerate(dev_manifest)}
    rows=[{**r,'transform':dev_transforms[r['id']].tolist()} for r in report['images'] if r['accepted'] and r['split']=='development']
    rows += [{**r,'split':'challenge'} for r in sequence]
    calibration=tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    captures={};backgrounds={};records=[];matrices=[];transforms=[];poses=[];targets=[]
    try:
        for row in rows:
            started=time.perf_counter();camera_id=row['camera_id'];name=row['id'];frame=row['frame_index']
            if row['split']=='development':raw=cv2.imread(str(root/'datasets/registered-baseline-v001'/f'{name}.png'))
            else:
                if camera_id not in captures:captures[camera_id]=cv2.VideoCapture(str(root/f'assets/recovered-inputs-v001/videos/{camera_id}.mp4'))
                capture=captures[camera_id];capture.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,raw=capture.read()
                if not ok:raise ValueError(f'Cannot read {name}')
            if camera_id not in backgrounds:backgrounds[camera_id]=cv2.imread(str(root/f'datasets/automatic-geometry-v001/background-{camera_id}.png'))
            view=prepare_mask(raw,None,backgrounds[camera_id]);camera=camera_values(calibration[camera_id]);matrix=camera['matrix']
            native=cv2.undistort(raw,matrix,camera['distortions'])
            if not cv2.imwrite(str(output/'native-images'/f'{name}.png'),native):raise IOError(name)
            record={**row,'crop_available':view is not None}
            if view is None:
                records.append(record);continue
            height,width=raw.shape[:2]
            mx,my=cv2.initUndistortRectifyMap(matrix,camera['distortions'],None,matrix,(width,height),cv2.CV_32FC1)
            mask=cv2.remap(view['mask'],mx,my,cv2.INTER_NEAREST)
            affine=crop_transform(mask)
            crop=cv2.warpAffine(native,affine[:2],(224,224))
            assert cv2.imwrite(str(output/'images'/f'{name}.png'),crop)
            assert cv2.imwrite(str(output/'masks'/f'{name}.png'),mask)
            record['preparation_seconds']=time.perf_counter()-started
            keypoints=predictions[name].copy();scale,left,top=row['transform']
            keypoints[:,:2]=(keypoints[:,:2]-[left,top])/scale
            started=time.perf_counter();pose,evidence=fit_keypoint_pose(features,keypoints,camera)
            record.update(dlc_fit_seconds=time.perf_counter()-started,dlc_fit=evidence,tensor_index=len(matrices))
            matrices.append(matrix);transforms.append(affine);poses.append(pose if pose is not None else np.full((4,4),np.nan))
            targets.append(reference.get(name,np.full((4,4),np.nan)));records.append(record)
            write_json(output/'progress.json',{'completed':len(records),'total':len(rows)})
    finally:
        for capture in captures.values():capture.release()
    included=[r for r in records if r['crop_available']]
    np.savez_compressed(output/'comparison-inputs.npz',image_ids=np.array([r['id'] for r in included]),
        native_intrinsics=np.stack(matrices),crop_transforms=np.stack(transforms),
        crop_intrinsics=np.stack(transforms)@np.stack(matrices),dlc_object_to_camera_mm=np.stack(poses),reference_object_to_camera_mm=np.stack(targets))
    write_json(output/'input-report.json',{'images':records,'dlc_predictions':str(dlc),
        'localization':'largest moving yellow component; same crop for both methods',
        'dlc_fit':'single-image PnP RANSAC confidence>=.6,6inliers,6px threshold,LM refinement; no cross-camera fusion'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--dlc',type=Path,required=True)
    a=p.parse_args();main(a.project,a.output,a.dlc)
