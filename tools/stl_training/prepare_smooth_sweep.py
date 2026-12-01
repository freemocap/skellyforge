"""Review-only slow rotation with fitted translation and exact video backgrounds."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from build_recording_labels import write_json


def prepare(root, previous, output):
    output.mkdir(parents=True,exist_ok=False);(output/'images').mkdir()
    manifest=json.loads((previous/'replacement-manifest.json').read_text())
    old=np.load(previous/'replacement-poses.npz')['object_to_camera_mm']
    cameras=manifest['calibration']
    camera_ids=sorted(k for k in cameras if k!='metadata')
    with np.load(root/'datasets/automatic-geometry-v001/geometry.npz') as g:
        features=g['feature_positions_mm'];names=g['feature_names']
    duration=10.;fps=10.;times=np.arange(int(duration*fps))/fps
    base=[]
    for i,row in enumerate(manifest['records']):
        if row['purpose']=='review_only' and np.isfinite(old[i]).all():
            rc=Rotation.from_rotvec(cameras[row['camera_id']]['rotation']).as_matrix()
            base.append(rc.T@old[i,:3,:3])
    initial=Rotation.from_matrix(np.array(base)).mean().as_matrix()
    rotations=initial@Rotation.from_rotvec(np.c_[np.zeros(len(times)),np.zeros(len(times)),times*2*np.pi/10]).as_matrix()
    records=[];poses=[];projected=[]
    for camera_id in camera_ids:
        c=cameras[camera_id];matrix=np.asarray(c['matrix']);dist=np.asarray(c['distortions'])
        rc=Rotation.from_rotvec(c['rotation']).as_matrix()
        anchors={int(r['frame_index']):old[i,:3,3] for i,r in enumerate(manifest['records']) if r['camera_id']==camera_id and np.isfinite(old[i]).all()}
        indices=np.array(sorted(anchors));translations=np.array([anchors[int(i)] for i in indices])
        capture=cv2.VideoCapture(str(root/f'assets/recovered-inputs-v001/videos/{camera_id}.mp4'))
        source_fps=capture.get(cv2.CAP_PROP_FPS)
        source_frames=np.round(600+times*source_fps).astype(int)
        translation=np.column_stack([np.interp(source_frames,indices,translations[:,d]) for d in range(3)])
        translation=savgol_filter(translation,11,2,axis=0)
        for j,frame in enumerate(source_frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES,int(frame));ok,image=capture.read()
            if not ok:raise ValueError(f'Cannot read {camera_id}:{frame}')
            height,width=image.shape[:2];scale=min(640/width,480/height);left=(640-width*scale)/2;top=(480-height*scale)/2
            prepared=cv2.warpAffine(image,np.array([[scale,0,left],[0,scale,top]]),(640,480))
            name=f'{camera_id}-sweep-{j:04d}';path=output/'images'/(name+'.png');cv2.imwrite(str(path),prepared)
            pose=np.eye(4);pose[:3,:3]=rc@rotations[j];pose[:3,3]=translation[j]
            xy=cv2.projectPoints(features,cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],matrix,dist)[0].reshape(-1,2)*scale+[left,top]
            center=cv2.projectPoints(np.zeros((1,3)),np.zeros(3),pose[:3,3],matrix,dist)[0].reshape(2)*scale+[left,top]
            records.append({'id':name,'camera_id':camera_id,'frame_index':j,'source_frame_index':int(frame),
                'source_time_seconds':float(frame/source_fps),'preview_time_seconds':float(times[j]),'video_fps':fps,
                'source_image':str(path),'transform':[scale,left,top],'target_center':center.tolist(),
                'purpose':'review_only','pose_source':'Smoothed fitted translation; authored 0.1 Hz world-consistent rotation'})
            poses.append(pose);projected.append(xy)
        capture.release()
    np.savez_compressed(output/'replacement-poses.npz',object_to_camera_mm=np.array(poses),feature_names=names)
    np.savez_compressed(output/'projected-keypoints.npz',keypoint_xy=np.array(projected),feature_names=names)
    write_json(output/'replacement-manifest.json',{'records':records,'calibration':cameras,'training_inputs':manifest['training_inputs'],
        'preview_fps':fps,'preview_duration_seconds':duration,'rotation_period_seconds':10,
        'contract':'Review only; slow authored rotation is augmentation, not estimated true orientation; new visibility labels required before training'})
    delta=Rotation.from_matrix(rotations[:-1].transpose(0,2,1)@rotations[1:]).magnitude()
    np.testing.assert_allclose(delta,2*np.pi/fps/10,atol=1e-8)
    print(json.dumps({'images':len(records),'duration_seconds':duration,'rotation_degrees_per_second':36,'maximum_rotation_step_degrees':float(np.rad2deg(delta).max())}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','previous','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();prepare(a.root,a.previous,a.output)
