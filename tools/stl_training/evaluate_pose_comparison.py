"""Score and render explicit rigid poses; no learned inference dependencies."""
import argparse
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from build_recording_labels import write_json
from silhouette_geometry import silhouette_depth,overlap_score


def project_points(pose,points,matrix):
    camera=points@pose[:3,:3].T+pose[:3,3]
    homogeneous=camera@matrix.T
    return homogeneous[:,:2]/homogeneous[:,2:]


def overlay(image,pose,vertices,faces,matrix,label,score):
    canvas=image.copy()
    if np.isfinite(pose).all():
        height,width=canvas.shape[:2];scale=min(1.,480/max(height,width))
        camera={'matrix':matrix,'distortions':np.zeros(5),'rotation':np.eye(3),'translation':np.zeros(3)}
        view={'camera':camera,'crop_origin':np.zeros(2),'crop_scale':scale}
        depth=silhouette_depth(vertices,faces,pose[:3,:3],pose[:3,3],view,size=480)
        mask=cv2.resize(np.isfinite(depth).astype(np.uint8),(round(480/scale),round(480/scale)),interpolation=cv2.INTER_NEAREST)[:height,:width]
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas,contours,-1,(40,240,70),3)
    cv2.putText(canvas,f'{label} IoU {score:.2f}' if score is not None else f'{label}: NO POSE',
                (12,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
    return canvas


def main(root,inputs,predictions,output,ffmpeg):
    cv2.setNumThreads(1);output.mkdir(parents=True,exist_ok=False)
    with np.load(inputs/'comparison-inputs.npz') as a:data={k:a[k] for k in a.files}
    with np.load(predictions) as a:
        if not np.array_equal(data['image_ids'],a['image_ids']):raise ValueError('Mismatched image identities')
        direct=a['object_to_camera_mm'].copy()
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as a:
        vertices,faces,features=a['vertices'],a['faces'],a['feature_positions_mm']
    records=json.loads((inputs/'input-report.json').read_text())['images']
    included={r['id']:r for r in records if r['crop_available']}
    methods={'direct-pose':direct,'dlc-pose':data['dlc_object_to_camera_mm']}
    results={};scores={};projections={}
    for label,poses in methods.items():
        method_scores=np.full(len(poses),np.nan);errors=np.full(len(poses),np.nan)
        for index,name in enumerate(data['image_ids']):
            pose=poses[index]
            if not np.isfinite(pose).all():continue
            mask=cv2.imread(str(inputs/'masks'/f'{name}.png'),cv2.IMREAD_GRAYSCALE)
            matrix=data['native_intrinsics'][index];affine=data['crop_transforms'][index]
            view={'camera':{'matrix':matrix,'distortions':np.zeros(5),'rotation':np.eye(3),'translation':np.zeros(3)},
                  'crop_origin':-affine[:2,2]/affine[0,0],'crop_scale':affine[0,0]*96/224}
            target=cv2.warpAffine(mask,affine[:2]*96/224,(96,96),flags=cv2.INTER_NEAREST)>0
            rendered=np.isfinite(silhouette_depth(vertices,faces,pose[:3,:3],pose[:3,3],view))
            method_scores[index]=overlap_score(rendered,target)
            target_pose=data['reference_object_to_camera_mm'][index]
            if included[str(name)]['split']=='development' and np.isfinite(target_pose).all():
                errors[index]=np.linalg.norm(project_points(pose,features,matrix)-project_points(target_pose,features,matrix),axis=-1).mean()
        scores[label]=method_scores;projections[label]=errors
        challenge=np.array([included[str(n)]['split']=='challenge' for n in data['image_ids']])
        valid=np.isfinite(method_scores)&challenge
        results[label]={'challenge_total_images':sum(r['split']=='challenge' for r in records),
            'challenge_solved_images':int(valid.sum()),'challenge_mean_iou':float(method_scores[valid].mean()) if valid.any() else None,
            'challenge_iou_above_half':int((method_scores[valid]>=.5).sum()),
            'development_solved_images':int(np.isfinite(errors).sum()),'development_mean_projected_error_pixels':float(np.nanmean(errors)) if np.isfinite(errors).any() else None}
    common=np.isfinite(scores['direct-pose'])&np.isfinite(scores['dlc-pose'])
    challenge=np.array([included[str(n)]['split']=='challenge' for n in data['image_ids']])
    common&=challenge
    for label in methods:results[label]['common_challenge_mean_iou']=float(scores[label][common].mean()) if common.any() else None
    lookup={str(n):i for i,n in enumerate(data['image_ids'])}
    camera_ids=sorted({r['camera_id'] for r in records});frames=sorted({r['frame_index'] for r in records if r['split']=='challenge'})
    fps=next(r['video_fps'] for r in records if r['split']=='challenge')/2
    for label,poses in methods.items():
        writer=cv2.VideoWriter(str(output/f'{label}-raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1088,540))
        if not writer.isOpened():raise IOError('Video writer failed')
        try:
            for frame in frames:
                portraits=[];landscapes=[]
                for camera in camera_ids:
                    name=f'{camera}-{frame}';image=cv2.imread(str(inputs/'native-images'/f'{name}.png'))
                    index=lookup.get(name);pose=poses[index] if index is not None else np.full((4,4),np.nan)
                    score=float(scores[label][index]) if index is not None and np.isfinite(scores[label][index]) else None
                    image=overlay(image,pose,vertices,faces,data['native_intrinsics'][index] if index is not None else np.eye(3),label,score)
                    if image.shape[0]>image.shape[1]:portraits.append(cv2.resize(image,(304,540)))
                    else:landscapes.append(cv2.resize(image,(480,270)))
                if len(portraits)!=2 or len(landscapes)!=2:raise ValueError('Expected two portrait and two landscape cameras for this recording')
                canvas=np.hstack((*portraits,np.vstack(landscapes)));writer.write(canvas)
                if frame==frames[len(frames)//2]:cv2.imwrite(str(output/f'{label}-preview.png'),canvas)
        finally:writer.release()
        subprocess.run([str(ffmpeg),'-y','-i',str(output/f'{label}-raw.mp4'),'-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output/f'{label}.mp4')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    np.savez_compressed(output/'frame-metrics.npz',image_ids=data['image_ids'],direct_iou=scores['direct-pose'],dlc_iou=scores['dlc-pose'],direct_development_error=projections['direct-pose'],dlc_development_error=projections['dlc-pose'])
    write_json(output/'comparison.json',{'methods':results,'common_challenge_images':int(common.sum()),
        'frames_per_camera':len(frames),'reference_semantics':'automatic per-image fits, not independent pose truth',
        'localization':'same moving-yellow mask for both; availability included in denominator',
        'megapose':'deferred: pretrained weights unavailable'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','inputs','predictions','output','ffmpeg']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();main(a.project,a.inputs,a.predictions,a.output,a.ffmpeg)
