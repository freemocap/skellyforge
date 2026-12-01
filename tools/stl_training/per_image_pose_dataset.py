"""Offline per-image pose labels; no multi-camera objective or training input.

Saved multi-view fits supply initial estimates only. Optimize each camera pose
against that image's silhouette. Coordinates: centered STL millimetres to OpenCV
camera (+x right, +y down, +z forward); saved images are undistorted.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tomllib

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from build_recording_labels import camera_values, prepare_mask, write_json
from silhouette_geometry import silhouette_depth, overlap_score


def camera_pose(object_world, camera):
    transform = np.eye(4)
    transform[:3, :3] = camera['rotation']
    transform[:3, 3] = camera['translation']
    return transform @ object_world


def crop_transform(mask, size=224, expansion=1.3):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError('Empty object mask')
    side = max(np.ptp(xx) + 1, np.ptp(yy) + 1) * expansion
    center = np.array([(xx.min()+xx.max())/2, (yy.min()+yy.max())/2])
    scale = size/side
    affine = np.eye(3)
    affine[:2, :2] *= scale
    affine[:2, 2] = (size-1)/2 - center*scale
    return affine


def refine_image_pose(vertices, faces, initial, view):
    rotation, translation = initial[:3, :3], initial[:3, 3]
    def candidate(delta):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix() @ rotation
        pose[:3, 3] = translation + delta[3:]
        return pose
    def score(pose):
        return overlap_score(np.isfinite(silhouette_depth(vertices, faces, pose[:3, :3], pose[:3, 3], view)), view['target'])
    before = score(initial)
    result = minimize(lambda delta: 1-score(candidate(delta)), np.zeros(6), method='Powell',
                      bounds=[(-.35,.35)]*3+[(-15.,15.)]*2+[(-80.,80.)],
                      options={'maxfev':500, 'xtol':.001, 'ftol':.0001})
    fitted = candidate(result.x)
    after = score(fitted)
    if after < before:
        fitted, after = initial.copy(), before
    if np.min((vertices @ fitted[:3,:3].T + fitted[:3,3])[:,2]) <= 0:
        raise ValueError('Object crosses camera plane')
    return fitted, {'initial_iou':float(before), 'refined_iou':float(after), 'evaluations':int(result.nfev)}


def process_image(arguments):
    root, output, row, initial_world = arguments
    root, output = Path(root), Path(output)
    cv2.setNumThreads(1)
    camera_id, frame = row['id'].rsplit('-', 1)
    image_path = root/'datasets/registered-baseline-v001'/f"{row['id']}.png"
    if not image_path.exists():
        image_path = root/'working/bootstrap-v001/mining-pool/native-images'/f"{row['id']}.png"
    image = cv2.imread(str(image_path))
    background = cv2.imread(str(root/f'datasets/automatic-geometry-v001/background-{camera_id}.png'))
    if image is None or background is None:
        raise ValueError(f'Missing image/background: {image_path}')
    view = prepare_mask(image, None, background)
    record = {**row, 'camera_id':camera_id, 'frame_index':int(frame), 'native_image':str(image_path),
              'native_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest()}
    if view is None:
        return {**record, 'accepted':False, 'reason':'missing_silhouette'}, None
    calibration = tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    camera = camera_values(calibration[camera_id])
    initial = camera_pose(initial_world, camera)
    view['camera'] = {**camera, 'rotation':np.eye(3), 'translation':np.zeros(3)}
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as geometry:
        vertices, faces = geometry['vertices'], geometry['faces']
    fitted, evidence = refine_image_pose(vertices, faces, initial, view)
    if evidence['refined_iou'] < .55:
        return {**record, **evidence, 'accepted':False, 'reason':'weak_silhouette'}, None
    matrix = camera['matrix']
    height, width = image.shape[:2]
    mx, my = cv2.initUndistortRectifyMap(matrix, camera['distortions'], None, matrix, (width,height), cv2.CV_32FC1)
    undistorted = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
    mask = cv2.remap(view['mask'], mx, my, cv2.INTER_NEAREST)
    affine = crop_transform(mask)
    crop = cv2.warpAffine(undistorted, affine[:2], (224,224))
    crop_mask = cv2.warpAffine(mask, affine[:2], (224,224), flags=cv2.INTER_NEAREST)
    for folder, value in [('images',crop), ('masks',crop_mask), ('native-images',undistorted)]:
        if not cv2.imwrite(str(output/folder/f"{row['id']}.png"), value):
            raise IOError('Image write failed')
    yy, xx = np.nonzero(mask)
    record.update(evidence, accepted=True, reason='per_image_refined', image=f"images/{row['id']}.png")
    return record, (fitted, matrix, affine@matrix, affine, np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1]))


def main(root, output):
    root, output = root.resolve(), output.resolve()
    if any((p/'.git').exists() for p in (output,*output.parents)) or 'worktrees' in output.parts:
        raise ValueError('Dataset must be outside worktrees')
    output.mkdir(parents=True, exist_ok=False)
    for folder in ['images','masks','native-images']:
        (output/folder).mkdir()
    source = root/'datasets/bootstrap-round-03-inputs-v001/input-manifest.json'
    rows = json.loads(source.read_text())['images']
    pose_lookup = {}
    paths = [root/'datasets/camera-refinement-v001/refined-labels.npz']
    paths += sorted((root/'working/bootstrap-v001').glob('round-*/geometry/proposals.npz'))
    for path in paths:
        with np.load(path) as arrays:
            for ci, camera in enumerate(arrays['camera_ids']):
                for fi, frame in enumerate(arrays['frame_indices']):
                    pose = arrays['camera_specific_object_to_world_mm'][ci,fi]
                    if np.isfinite(pose).all():
                        pose_lookup[f'{camera}-{frame}'] = pose.copy()
    missing = [r['id'] for r in rows if r['id'] not in pose_lookup]
    if missing:
        raise ValueError(f'Missing seed poses: {missing}')
    write_json(output/'policy.json', {'target':'per-image object_to_camera_mm', 'camera_axes':'OpenCV x-right y-down z-forward',
        'seed_provenance':'previous multi-view fits followed by per-camera refinement',
        'objective':'single-image silhouette IoU only; no shared-pose penalty or cross-camera loss',
        'units':'mm', 'intrinsics':'original calibrated intrinsics; images undistorted before crop',
        'crop_size':224, 'crop_expansion':1.3, 'minimum_iou':.55, 'maximum_evaluations':500,
        'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'reference_semantics':'automatic estimates, not independent ground truth'})
    records, values = [], []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for record, value in pool.map(process_image, [(str(root),str(output),r,pose_lookup[r['id']]) for r in rows]):
            records.append(record)
            if value is not None:
                values.append(value)
            write_json(output/'progress.json', {'completed':len(records),'total':len(rows),'accepted':len(values)})
    accepted = [r for r in records if r['accepted']]
    if not any(r['split']=='development' for r in accepted) or not any(r['split']=='training' for r in accepted):
        raise ValueError('Both train and development labels required')
    for index, record in enumerate(accepted):
        record['tensor_index'] = index
    np.savez_compressed(output/'pose-labels.npz', image_ids=np.array([r['id'] for r in accepted]),
        split_names=np.array([r['split'] for r in accepted]),
        object_to_camera_mm=np.stack([v[0] for v in values]), native_intrinsics=np.stack([v[1] for v in values]),
        crop_intrinsics=np.stack([v[2] for v in values]), crop_transforms=np.stack([v[3] for v in values]),
        native_boxes_xyxy=np.stack([v[4] for v in values]))
    write_json(output/'dataset-report.json', {'images':records,'accepted':len(accepted),
        'training_images':sum(r['split']=='training' for r in accepted),
        'development_images':sum(r['split']=='development' for r in accepted)})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.project,args.output)
