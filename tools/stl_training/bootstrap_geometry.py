"""Automatic label qualification independent of detector confidence or training loss."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tomllib
import cv2
import numpy as np
from build_recording_labels import camera_values,prepare_mask,write_json
from silhouette_geometry import fit_pose,project_points,silhouette_depth
from camera_refinement import refine_camera_pose


def point_support(vertices,faces,features,pose,view):
    xy,z=project_points(features,pose[:3,:3],pose[:3,3],view['camera'])
    depth=silhouette_depth(vertices,faces,pose[:3,:3],pose[:3,3],view)
    local=np.rint((xy-view['crop_origin'])*view['crop_scale']).astype(int)
    native=np.rint(xy).astype(int);height,width=view['mask'].shape
    inside=(local>=0).all(-1)&(local<depth.shape[0]).all(-1)&(native>=0).all(-1)&(native[:,0]<width)&(native[:,1]<height)&(z>0)
    valid=np.zeros(len(features),bool);ids=np.flatnonzero(inside)
    reference=depth[local[ids,1],local[ids,0]]
    distance=cv2.distanceTransform(255-view['mask'],cv2.DIST_L2,5)
    valid[ids]=np.isfinite(reference)&(z[ids]<=reference+2.)&(distance[native[ids,1],native[ids,0]]<=3.)
    return xy,valid


def consensus_views(scores):
    scores=np.asarray(scores)
    median=np.median(scores);mad=np.median(np.abs(scores-median))
    # An absolute floor prevents a zero MAD from treating tiny differences as outliers.
    return (scores>=.55)&(scores>=median-max(.15,2.5*1.4826*mad))


def fit_candidate(args):
    root,experiment,frame=Path(args[0]),Path(args[1]),int(args[2]);cv2.setNumThreads(1)
    source=root/'datasets/automatic-geometry-v001';pool=experiment/'mining-pool'
    with np.load(source/'geometry.npz') as a:g={k:a[k] for k in a.files}
    with np.load(pool/'pool-arrays.npz') as a:cameras=a['camera_ids'].copy()
    calibration=tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    views=[];indices=[]
    for ci,camera in enumerate(cameras):
        image=cv2.imread(str(pool/'native-images'/f'{camera}-{frame}.png'))
        background=cv2.imread(str(source/f'background-{camera}.png'))
        view=prepare_mask(image,None,background)
        if view is not None:view['camera']=camera_values(calibration[camera]);views.append(view);indices.append(ci)
    xy=np.full((len(cameras),len(g['feature_names']),2),np.nan);valid=np.zeros(xy.shape[:-1],bool)
    poses=np.full((len(cameras),4,4),np.nan);shared=np.full((4,4),np.nan)
    scores=np.zeros(len(cameras));reasons=['missing_mask']*len(cameras);evidence=[]
    if len(views)<3:return frame,xy,valid,poses,shared,scores,{'frame_index':frame,'reasons':['fewer_than_three_masks']*len(cameras),'evidence':[]}
    candidates=fit_pose(g['vertices'],g['faces'],views)
    good=consensus_views(candidates[0][3]);discarded=[]
    if good.sum()>=3 and not good.all():
        discarded=[indices[i] for i in np.flatnonzero(~good)]
        views=[v for i,v in enumerate(views) if good[i]];indices=[c for i,c in enumerate(indices) if good[i]]
        candidates=fit_pose(g['vertices'],g['faces'],views)
    mean,r,t,view_scores,_=candidates[0];shared=np.eye(4);shared[:3,:3]=r;shared[:3,3]=t
    if consensus_views(view_scores).sum()<3:
        return frame,xy,valid,poses,shared,scores,{'frame_index':frame,'reasons':['insufficient_cross_camera_consensus']*len(cameras),'evidence':[{'view_iou':view_scores.tolist()}]}
    for ci in discarded:reasons[ci]='cross_camera_outlier'
    for vi,(ci,view) in enumerate(zip(indices,views)):
        points,support=point_support(g['vertices'],g['faces'],g['feature_positions_mm'],shared,view)
        alternative,_=project_points(g['feature_positions_mm'],candidates[1][1],candidates[1][2],view['camera'])
        disagreement=float(np.percentile(np.linalg.norm(points-alternative,axis=-1),95))
        ambiguous=mean-candidates[1][0]<.03 and disagreement>8.
        pose=shared.copy();reason='accepted';detail={'before_iou':float(view_scores[vi]),'after_iou':float(view_scores[vi]),'accepted':False}
        if ambiguous:reason='ambiguous_shared_pose';support[:]=False
        elif view_scores[vi]<.55:reason='weak_silhouette';support[:]=False
        elif support.sum()<8:reason='insufficient_supported_points';support[:]=False
        else:
            pose,points,detail=refine_camera_pose(g['vertices'],g['faces'],g['feature_positions_mm'],shared,view,support)
            _,updated=point_support(g['vertices'],g['faces'],g['feature_positions_mm'],pose,view)
            support&=updated
        xy[ci]=points;valid[ci]=support;poses[ci]=pose;scores[ci]=detail['after_iou'];reasons[ci]=reason
        evidence.append({'camera_id':str(cameras[ci]),'reason':reason,'point_count':int(support.sum()),
                         'alternative_p95_pixels':disagreement,'shared_score_margin':float(mean-candidates[1][0]),**detail})
    return frame,xy,valid,poses,shared,scores,{'frame_index':frame,'reasons':reasons,'evidence':evidence}


def audit_existing(root,experiment,inputs):
    source=root/'datasets/automatic-geometry-v001'
    with np.load(inputs/'input-labels.npz') as a:labels={k:a[k] for k in a.files}
    manifest=json.loads((inputs/'input-manifest.json').read_text());valid=labels['label_valid'].copy();records=[]
    for index,row in enumerate(manifest['images']):
        if row['split']!='training' or not valid[index].any():continue
        camera=row['id'].split('-')[0]
        path=root/'datasets/registered-baseline-v001'/f"{row['id']}.png"
        if not path.exists():path=experiment/'mining-pool/native-images'/f"{row['id']}.png"
        image=cv2.imread(str(path));background=cv2.imread(str(source/f'background-{camera}.png'))
        view=prepare_mask(image,None,background)
        before=int(valid[index].sum())
        if view is None:valid[index]=False;reason='missing_yellow_motion_support'
        else:
            scale,left,top=labels['image_transforms'][index]
            points=(labels['keypoint_xy'][index]-np.array([left,top]))/scale
            ids=np.flatnonzero(valid[index]);xy=points[ids];finite=np.isfinite(xy).all(-1)
            native=np.rint(np.nan_to_num(xy)).astype(int);h,w=image.shape[:2]
            inside=finite&(native>=0).all(-1)&(native[:,0]<w)&(native[:,1]<h)
            supported=np.zeros(len(ids),bool);local=np.flatnonzero(inside)
            distance=cv2.distanceTransform(255-view['mask'],cv2.DIST_L2,5)
            supported[local]=distance[native[local,1],native[local,0]]<=3.
            valid[index,ids]&=supported;reason='unsupported_projection' if not supported.all() else 'retained_geometry_supported'
        records.append({'image_id':row['id'],'reason':reason,'before_points':before,'after_points':int(valid[index].sum())})
    return valid,records


def main(root,experiment,round_number,inputs):
    selection=json.loads((experiment/f'round-{round_number:02d}/mining/selection.json').read_text())
    output=experiment/f'round-{round_number:02d}/geometry';output.mkdir(exist_ok=False)
    frames=[r['frame_index'] for r in selection['selected']]
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as a:feature_names=a['feature_names'];features=a['feature_positions_mm']
    with np.load(experiment/'mining-pool/pool-arrays.npz') as a:cameras=a['camera_ids']
    results=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(fit_candidate,[(str(root),str(experiment),f) for f in frames]):
            results.append(result);print(json.dumps(result[-1]),flush=True)
            write_json(output/'progress.json',{'completed':len(results),'total':len(frames)})
    if not results:raise ValueError('No new candidates remain')
    np.savez_compressed(output/'proposals.npz',frame_indices=frames,camera_ids=cameras,feature_names=feature_names,
                        feature_positions_mm=features,keypoint_xy=np.stack([r[1] for r in results],axis=1),
                        label_valid=np.stack([r[2] for r in results],axis=1),camera_specific_object_to_world_mm=np.stack([r[3] for r in results],axis=1),
                        shared_object_to_world_mm=np.stack([r[4] for r in results]),view_iou=np.stack([r[5] for r in results],axis=1))
    audited,records=audit_existing(root,experiment,inputs)
    np.savez_compressed(output/'existing-label-audit.npz',label_valid=audited)
    write_json(output/'geometry-report.json',{'events':[r[-1] for r in results],'existing_label_audit':records,
                'old_points_quarantined':sum(r['before_points']-r['after_points'] for r in records),
                'cross_camera_rule':'at least three masks and three IoUs >=0.55; median/MAD trim worst camera then refit once',
                'ambiguity_rule':'shared score margin <0.03 and alternative p95 shift >8px rejects that camera',
                'manual_decisions':False,'labels_are_automatic_estimates':True})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','experiment','inputs']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--round',type=int,required=True,dest='round_number');a=p.parse_args();main(a.project,a.experiment,a.round_number,a.inputs)
