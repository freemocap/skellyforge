"""Offline calibrated rigid mesh fitting; world millimetres, integer pixel centres.

No Tracker/Core imports. Rasterization uses compiled array code. Colour support
is evidence for an estimated pose, never independently measured ground truth.
"""
import cv2
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


@njit(cache=False)
def raster_depth(points, faces, size):
    depth=np.full((size,size),np.inf)
    for face in faces:
        a,b,c=points[face[0]],points[face[1]],points[face[2]]
        if min(a[2],b[2],c[2])<=0:
            continue
        denominator=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(denominator)<1e-10:
            continue
        x0,x1=max(0,int(np.floor(min(a[0],b[0],c[0])))),min(size-1,int(np.ceil(max(a[0],b[0],c[0]))))
        y0,y1=max(0,int(np.floor(min(a[1],b[1],c[1])))),min(size-1,int(np.ceil(max(a[1],b[1],c[1]))))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/denominator
                v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/denominator
                w=1-u-v
                if min(u,v,w)>=-1e-7:
                    z=1/(u/a[2]+v/b[2]+w/c[2])
                    if z<depth[y,x]:
                        depth[y,x]=z
    return depth


def project_points(points,rotation,translation,camera):
    world=points@rotation.T+translation
    camera_points=world@camera['rotation'].T+camera['translation']
    xy=cv2.projectPoints(world,Rotation.from_matrix(camera['rotation']).as_rotvec(),camera['translation'],camera['matrix'],camera['distortions'])[0].reshape(-1,2)
    return xy,camera_points[:,2]


def silhouette_depth(vertices,faces,rotation,translation,view,size=96):
    xy,z=project_points(vertices,rotation,translation,view['camera'])
    xy=(xy-view['crop_origin'])*view['crop_scale']
    return raster_depth(np.column_stack((xy,z)),faces,size)


def overlap_score(prediction,target):
    return np.count_nonzero(prediction&target)/max(1,np.count_nonzero(prediction|target))


def centroid_position(views):
    matrices,vectors=[],[]
    for view in views:
        camera=view['camera']
        pixel=np.asarray(view['centroid'],np.float64).reshape(1,1,2)
        ray=cv2.undistortPoints(pixel,camera['matrix'],camera['distortions']).reshape(2)
        direction=camera['rotation'].T@np.r_[ray,1.]
        direction/=np.linalg.norm(direction)
        matrix=np.eye(3)-np.outer(direction,direction)
        origin=-camera['rotation'].T@camera['translation']
        matrices.append(matrix)
        vectors.append(matrix@origin)
    return np.linalg.solve(np.sum(matrices,axis=0),np.sum(vectors,axis=0))


def fit_pose(vertices,faces,views,seed=20261103):
    if len(views)<2:
        raise ValueError('At least two calibrated masks are required')
    translation=centroid_position(views)
    rotations=Rotation.random(384,random_state=seed).as_matrix()
    def score(rotation,position):
        return np.array([overlap_score(np.isfinite(silhouette_depth(vertices,faces,rotation,position,v)),v['target']) for v in views])
    coarse=np.asarray([score(r,translation).mean() for r in rotations])
    seeds=[]
    for index in np.argsort(coarse)[::-1]:
        rotation=rotations[index]
        if all(Rotation.from_matrix(rotation@r.T).magnitude()>.5 for r in seeds):
            seeds.append(rotation)
        if len(seeds)==3:
            break
    results=[]
    for rotation in seeds:
        def objective(delta):
            r=Rotation.from_rotvec(delta[:3]).as_matrix()@rotation
            return 1-score(r,translation+delta[3:]).mean()
        result=minimize(objective,np.zeros(6),method='Powell',bounds=[(-.55,.55)]*3+[(-12.,12.)]*3,options={'maxfev':500,'xtol':.002,'ftol':.0005})
        r=Rotation.from_rotvec(result.x[:3]).as_matrix()@rotation
        t=translation+result.x[3:]
        results.append((score(r,t).mean(),r,t,score(r,t),int(result.nfev)))
    return sorted(results,key=lambda item:item[0],reverse=True)


def select_surface_features(vertices,count=50):
    """Deterministic farthest-point vertices; persist coordinates and identities."""
    vertices=np.unique(np.asarray(vertices,np.float64),axis=0)
    if len(vertices)<count:
        raise ValueError('Insufficient distinct vertices')
    selected=[int(np.argmax(np.linalg.norm(vertices-vertices.mean(0),axis=1)))]
    distances=np.full(len(vertices),np.inf)
    for _ in range(count-1):
        distances=np.minimum(distances,np.sum((vertices-vertices[selected[-1]])**2,axis=1))
        selected.append(int(np.argmax(distances)))
    return vertices[selected]
