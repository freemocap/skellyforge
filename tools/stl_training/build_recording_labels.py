"""Generate versioned rigid-pose label proposals from files, without manual clicks."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
import tomllib
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from silhouette_geometry import fit_pose,project_points,silhouette_depth,select_surface_features


def write_json(path,value):
    path=Path(path);temporary=path.with_suffix('.pending')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def camera_values(value):
    return {'matrix':np.asarray(value['matrix'],float),'distortions':np.asarray(value['distortions'],float),'rotation':Rotation.from_rotvec(value['rotation']).as_matrix(),'translation':np.asarray(value['translation'],float)}


def prepare_mask(image,predictions,background):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([18,100,60]),np.array([42,255,255]))
    moving=np.max(np.abs(image.astype(np.int16)-background.astype(np.int16)),axis=-1)>18
    mask[~moving]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask)
    eligible=np.flatnonzero((stats[:,cv2.CC_STAT_AREA]>=35)&(stats[:,cv2.CC_STAT_AREA]<image.shape[0]*image.shape[1]*.15))
    eligible=eligible[eligible!=0]
    if not len(eligible):
        return None
    areas=stats[eligible,cv2.CC_STAT_AREA]
    # Recovered models have unknown training quality: never force their centre
    # onto a different component. Motion and yellow area select the candidate.
    choice=eligible[np.argmax(areas)]
    mask=(labels==choice).astype(np.uint8)*255
    x,y,w,h,area=stats[choice]
    side=float(max(w,h)*1.6);origin=np.array([x+w/2,y+h/2])-side/2;scale=96/side
    transform=np.array([[scale,0,-origin[0]*scale],[0,scale,-origin[1]*scale]])
    target=cv2.warpAffine(mask,transform,(96,96),flags=cv2.INTER_NEAREST)>0
    return {'mask':mask,'target':target,'crop_origin':origin,'crop_scale':scale,'centroid':centroids[choice],'mask_area':int(area)}


def fit_event(arguments):
    project,output,frame=Path(arguments[0]),Path(arguments[1]),arguments[2]
    cv2.setNumThreads(1);started=time.perf_counter()
    target=output/f'event-{frame}.npz'
    if target.exists():
        return str(target)
    source=project/'datasets/registered-baseline-v001';assets=project/'assets/recovered-inputs-v001'
    predictions=np.load(source/'predictions.npz');cameras=predictions['camera_ids'].tolist();fi=predictions['frame_indices'].tolist().index(frame)
    calibration=tomllib.loads((assets/'calibration/cameras.toml').read_text())
    geometry=np.load(output/'geometry.npz');vertices,faces,features=geometry['vertices'],geometry['faces'],geometry['feature_positions_mm']
    views=[];view_indices=[]
    for ci,camera in enumerate(cameras):
        image=cv2.imread(str(source/f'{camera}-{frame}.png'))
        background=cv2.imread(str(output/f'background-{camera}.png'))
        mask=prepare_mask(image,predictions['keypoint_values'][:,ci,fi],background)
        if mask is not None:
            mask.update(camera=camera_values(calibration[camera]),camera_id=camera)
            views.append(mask);view_indices.append(ci)
    xy=np.full((len(cameras),len(features),2),np.nan);valid=np.zeros(xy.shape[:-1],bool);visible=valid.copy();quality=np.zeros(len(cameras));ambiguity=np.full(len(cameras),np.nan)
    if len(views)<2:
        status='unsupported_masks';pose=np.full((4,4),np.nan);mean_iou=0.;alternatives=[]
    else:
        candidates=fit_pose(vertices,faces,views)
        best=candidates[0];mean_iou,r,t,scores,_=best
        pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=t
        alternatives=[{'mean_iou':float(c[0]),'evaluations':c[4]} for c in candidates]
        for vi,(ci,view) in enumerate(zip(view_indices,views)):
            points,z=project_points(features,r,t,view['camera']);xy[ci]=points
            other,_=project_points(features,candidates[1][1],candidates[1][2],view['camera'])
            ambiguity[ci]=np.percentile(np.linalg.norm(points-other,axis=1),95)
            depth=silhouette_depth(vertices,faces,r,t,view)
            local=np.rint((points-view['crop_origin'])*view['crop_scale']).astype(int)
            inside=(local>=0).all(-1)&(local<96).all(-1)&(z>0)
            indices=np.flatnonzero(inside)
            reference_depth=depth[local[indices,1],local[indices,0]]
            visible[ci,indices]=np.isfinite(reference_depth)&(z[indices]<=reference_depth+2.)
            native=np.rint(points).astype(int);h,w=view['mask'].shape
            in_image=(native[:,0]>=0)&(native[:,0]<w)&(native[:,1]>=0)&(native[:,1]<h)
            distance=cv2.distanceTransform(255-view['mask'],cv2.DIST_L2,5)
            supported=np.zeros(len(features),bool);ids=np.flatnonzero(in_image)
            supported[ids]=distance[native[ids,1],native[ids,0]]<=3.
            ambiguous=(candidates[0][0]-candidates[1][0]<.03 and ambiguity[ci]>8.)
            quality[ci]=scores[vi]
            valid[ci]=visible[ci]&supported&(scores[vi]>=.55)&(not ambiguous)
        status='estimated'
    np.savez_compressed(target,keypoint_xy=xy,label_valid=valid,model_visible=visible,view_iou=quality,alternative_disagreement_pixels=ambiguity,object_to_world_mm=pose,camera_ids=cameras,frame_index=frame)
    write_json(output/f'event-{frame}.json',{'frame_index':frame,'status':status,'mean_iou':float(mean_iou),'valid_points':int(valid.sum()),'alternatives':alternatives,'elapsed_seconds':time.perf_counter()-started,'reference_semantics':'automatic geometry estimates; not ground truth'})
    return str(target)


def main(project,output):
    project=project.resolve();output=output.resolve()
    if any((p/'.git').exists() for p in (output,*output.parents)):
        raise ValueError('Generated labels must live outside checkouts')
    output.mkdir(parents=True,exist_ok=False)
    meshpath=project/'assets/recovered-inputs-v001/geometry/3DBenchy.stl'
    mesh=trimesh.load_mesh(meshpath,process=True)
    center=mesh.bounds.mean(0);mesh.vertices-=center
    features=select_surface_features(mesh.vertices,50)
    simplified=mesh.simplify_quadric_decimation(face_count=1600)
    names=np.array([f'surface_feature_{i+1:03d}' for i in range(len(features))])
    np.savez_compressed(output/'geometry.npz',vertices=simplified.vertices,faces=simplified.faces,feature_positions_mm=features,feature_names=names,source_mesh_center_mm=center)
    write_json(output/'policy.json',{'schema_version':1,'mesh_sha256':hashlib.sha256(meshpath.read_bytes()).hexdigest(),'units':'mm; user confirmed standard size print','source_mesh_to_object':'subtract stored source_mesh_center_mm; no axis rotation','source_extent_mm':mesh.extents.tolist(),'feature_identity':'new deterministic surface schema; not old ONNX keypoint identities','visibility_depth_tolerance_mm':2.,'minimum_view_iou':.55,'maximum_alternative_disagreement_pixels':8.,'ambiguity_score_margin':.03,'maximum_mask_distance_pixels':3.,'coarse_rotation_count':384,'refined_hypotheses':3,'manual_labels':False})
    predictions=np.load(project/'datasets/registered-baseline-v001/predictions.npz');frames=predictions['frame_indices']
    for camera in predictions['camera_ids']:
        images=[cv2.imread(str(project/'datasets/registered-baseline-v001'/f'{camera}-{frame}.png')) for frame in frames if frame>140 and not 540<=frame<=900]
        background=np.median(np.stack(images),axis=0).astype(np.uint8)
        assert cv2.imwrite(str(output/f'background-{camera}.png'),background)
    write_json(output/'mask-policy.json',{'hsv_lower':[18,100,60],'hsv_upper':[42,255,255],'minimum_background_difference':18,'background_frames':[int(f) for f in frames if f>140 and not 540<=f<=900],'selection':'largest moving yellow component; no model-centre constraint'})
    write_json(output/'split-policy.json',{'development_frames':[20,60,100],'excluded_guard_frames':[140],'challenge_frames':[600,660,720,780,840],'training_frames':[int(f) for f in frames if f>140 and not 540<=f<=900],'semantics':'Development interval reserved before training after exploratory label inspection; not a blind accuracy test. Challenge interval retained even without qualified references.'})
    with ProcessPoolExecutor(max_workers=3) as pool:
        for path in pool.map(fit_event,[(str(project),str(output),int(f)) for f in frames]):
            print(path,flush=True)
    results=[np.load(output/f'event-{f}.npz') for f in frames]
    arrays={name:np.stack([r[name] for r in results],axis=1) for name in ['keypoint_xy','label_valid','model_visible','view_iou','alternative_disagreement_pixels']}
    arrays.update(feature_names=names,feature_positions_mm=features,camera_ids=predictions['camera_ids'],frame_indices=frames,evaluation_frames=predictions['evaluation_frames'],object_to_world_mm=np.stack([r['object_to_world_mm'] for r in results]))
    np.savez_compressed(output/'labels.npz',**arrays)
    write_json(output/'summary.json',{'frames':len(frames),'valid_points':int(arrays['label_valid'].sum()),'views_with_labels':int(arrays['label_valid'].any(-1).sum()),'mean_view_iou':float(arrays['view_iou'].mean()),'automatic_estimates_not_ground_truth':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();main(args.project,args.output)
