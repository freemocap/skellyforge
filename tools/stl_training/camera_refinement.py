"""Bounded per-image pose correction AFTER the calibrated shared-pose fit.

The returned pose belongs to one camera image, not a new shared world trajectory.
The original pose remains the fallback if refinement would degrade support.
"""
import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from silhouette_geometry import silhouette_depth, overlap_score, project_points


def refine_camera_pose(vertices, faces, features, shared_pose, view, required_points,
                       max_rotation_radians=.20, max_translation_mm=4., max_shift_pixels=12.):
    rotation=shared_pose[:3,:3].copy();translation=shared_pose[:3,3].copy()
    original_xy,_=project_points(features,rotation,translation,view['camera'])
    required=np.asarray(required_points,bool)
    initial_depth=silhouette_depth(vertices,faces,rotation,translation,view)
    original_iou=overlap_score(np.isfinite(initial_depth),view['target'])
    if not np.any(view['target']):
        return shared_pose.copy(),original_xy,{'before_iou':original_iou,'after_iou':original_iou,'accepted':False,'evaluations':0,'max_shift_pixels':0.}
    distance=cv2.distanceTransform(255-view['mask'],cv2.DIST_L2,5)
    def candidate(delta):
        return Rotation.from_rotvec(delta[:3]).as_matrix()@rotation,translation+delta[3:]
    def objective(delta):
        r,t=candidate(delta)
        score=overlap_score(np.isfinite(silhouette_depth(vertices,faces,r,t,view)),view['target'])
        xy,_=project_points(features,r,t,view['camera'])
        displacement=np.mean(np.sum((xy-original_xy)**2,axis=-1))
        return 1-score+.005*displacement/max_shift_pixels**2
    result=minimize(objective,np.zeros(6),method='Powell',
                    bounds=[(-max_rotation_radians,max_rotation_radians)]*3+[(-max_translation_mm,max_translation_mm)]*3,
                    options={'maxfev':700,'xtol':.0005,'ftol':.0001})
    best_pose=shared_pose.copy();best_xy=original_xy.copy();best_iou=original_iou
    # Backtracking retains an improvement when the full update loses old label support.
    for fraction in [1.,.5,.25,.125]:
        r,t=candidate(result.x*fraction)
        xy,z=project_points(features,r,t,view['camera'])
        if not np.isfinite(xy).all() or np.max(np.linalg.norm(xy-original_xy,axis=-1))>max_shift_pixels:
            continue
        depth=silhouette_depth(vertices,faces,r,t,view)
        score=overlap_score(np.isfinite(depth),view['target'])
        if score<=best_iou+1e-8:continue
        native=np.rint(xy[required]).astype(int)
        local=np.rint((xy[required]-view['crop_origin'])*view['crop_scale']).astype(int)
        height,width=view['mask'].shape
        if not ((native>=0).all() and (native[:,0]<width).all() and (native[:,1]<height).all()
                and (local>=0).all() and (local<depth.shape[0]).all() and (z[required]>0).all()):continue
        reference_depth=depth[local[:,1],local[:,0]]
        if not (np.isfinite(reference_depth).all() and (z[required]<=reference_depth+2.).all()
                and (distance[native[:,1],native[:,0]]<=3.).all()):continue
        best_pose=np.eye(4);best_pose[:3,:3]=r;best_pose[:3,3]=t
        best_xy=xy;best_iou=score
    return best_pose,best_xy,{'before_iou':float(original_iou),'after_iou':float(best_iou),
           'accepted':bool(best_iou>original_iou+1e-8),'evaluations':int(result.nfev),
           'max_shift_pixels':float(np.max(np.linalg.norm(best_xy-original_xy,axis=-1)))}
