"""Apply the same rigid fit and silhouette scoring to a new keypoint detector."""
import argparse
import json
from pathlib import Path
import tomllib
import cv2
import numpy as np
from build_recording_labels import camera_values, write_json
from prepare_pose_comparison import fit_keypoint_pose
from evaluate_pose_comparison import project_points
from silhouette_geometry import silhouette_depth, overlap_score


def compare(root, predictions, output):
    output.mkdir(parents=True,exist_ok=False)
    inputs=root/'working/pose-experiment-v001/comparison-inputs'
    with np.load(inputs/'comparison-inputs.npz') as archive:data={k:archive[k] for k in archive.files}
    records=json.loads((inputs/'input-report.json').read_text())['images']
    rows={r['id']:r for r in records}
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as archive:
        features,vertices,faces=archive['feature_positions_mm'],archive['vertices'],archive['faces']
        names=archive['feature_names']
    with np.load(predictions) as archive:
        np.testing.assert_array_equal(names,archive['feature_names'])
        lookup={Path(str(name)).stem:archive['keypoint_values'][i].copy() for i,name in enumerate(archive['image_names'])}
    calibration=tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    candidate=[];evidence=[]
    for name in data['image_ids']:
        row=rows[str(name)]
        points=lookup[str(name)].copy()
        scale,left,top=row['transform']
        points[:,:2]=(points[:,:2]-[left,top])/scale
        pose,reason=fit_keypoint_pose(features,points,camera_values(calibration[row['camera_id']]))
        candidate.append(pose if pose is not None else np.full((4,4),np.nan));evidence.append(reason)
    scores={};errors={};methods={'yolo':np.array(candidate),'dlc':data['dlc_object_to_camera_mm']}
    challenge=np.array([rows[str(name)]['split']=='challenge' for name in data['image_ids']])
    for method,poses in methods.items():
        values=np.full(len(poses),np.nan);deviations=np.full(len(poses),np.nan)
        for index,pose in enumerate(poses):
            if not np.isfinite(pose).all():continue
            name=str(data['image_ids'][index]);matrix=data['native_intrinsics'][index];affine=data['crop_transforms'][index]
            mask=cv2.imread(str(inputs/'masks'/(name+'.png')),cv2.IMREAD_GRAYSCALE)
            target=cv2.warpAffine(mask,affine[:2]*96/224,(96,96),flags=cv2.INTER_NEAREST)>0
            view={'camera':{'matrix':matrix,'distortions':np.zeros(5),'rotation':np.eye(3),'translation':np.zeros(3)},
                'crop_origin':-affine[:2,2]/affine[0,0],'crop_scale':affine[0,0]*96/224}
            rendered=np.isfinite(silhouette_depth(vertices,faces,pose[:3,:3],pose[:3,3],view))
            values[index]=overlap_score(rendered,target)
            reference=data['reference_object_to_camera_mm'][index]
            if not challenge[index] and np.isfinite(reference).all():
                deviations[index]=np.linalg.norm(project_points(pose,features,matrix)-project_points(reference,features,matrix),axis=1).mean()
        scores[method]=values;errors[method]=deviations
    common=challenge & np.isfinite(scores['yolo']) & np.isfinite(scores['dlc'])
    summary={}
    for method in methods:
        selected=challenge & np.isfinite(scores[method]);valid=np.isfinite(errors[method])
        summary[method]={'challenge_total':int(challenge.sum()),'challenge_solved':int(selected.sum()),
            'silhouette_iou':float(scores[method][selected].mean()) if selected.any() else None,
            'common_silhouette_iou':float(scores[method][common].mean()) if common.any() else None,
            'development_solved':int(valid.sum()),'development_projected_error':float(errors[method][valid].mean()) if valid.any() else None}
    np.savez_compressed(output/'fitted-poses.npz',image_ids=data['image_ids'],object_to_camera_mm=np.array(candidate))
    write_json(output/'comparison.json',{'methods':summary,'common_challenge_images':int(common.sum()),
        'reference_semantics':'Automatic pose reference and yellow silhouette evidence, not ground truth',
        'fit_policy':'Same confidence0.6,6inliers,6pixel RANSAC and LM refinement for both methods','candidate_fits':evidence})
    print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','predictions','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();compare(args.root,args.predictions,args.output)
