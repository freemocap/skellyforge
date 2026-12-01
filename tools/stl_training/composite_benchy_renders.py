"""Apply calibrated distortion and recorded backgrounds to Blender RGBA renders."""
import argparse
import json
from pathlib import Path
import subprocess
import tomllib
import cv2
import numpy as np
from validate_benchy_renders import validate_prepared


def compose(root, renders, output):
    output.mkdir(parents=True, exist_ok=False)
    calibration = tomllib.loads((root/'assets/recovered-inputs-v001/calibration/cameras.toml').read_text())
    with np.load(renders/'render-labels.npz') as archive:
        labels = {key:archive[key] for key in archive.files}
    with np.load(root/'datasets/automatic-geometry-v001/labels.npz') as archive:
        background_labels = {key:archive[key] for key in archive.files}
    maps = {}
    rows = []
    transformed = []
    distorted_values = []
    by_frame = {}
    for index,name in enumerate(labels['image_names']):
        camera,_,frame = str(name).split('-')
        row = calibration[camera]
        background_frame = (180,300,420)[(int(frame)//16)%3]
        background_key = (camera,background_frame)
        if background_key not in maps:
            width,height = np.array(row['size'])//2
            matrix = np.asarray(row['matrix'],float).copy();matrix[:2]*=.5
            distortion = np.asarray(row['distortions'])
            yy,xx=np.mgrid[:height,:width]
            grid=np.stack((xx,yy),axis=-1).astype(np.float32)
            source=cv2.undistortPoints(grid.reshape(-1,1,2),matrix,distortion,P=matrix).reshape(height,width,2)
            background=cv2.imread(str(root/f'datasets/registered-baseline-v001/{camera}-{background_frame}.png'))
            if background is None:raise ValueError('Missing recorded background')
            ci=background_labels['camera_ids'].tolist().index(camera)
            fi=background_labels['frame_indices'].tolist().index(background_frame)
            original_points=background_labels['keypoint_xy'][ci,fi]
            lower=np.maximum(0,np.floor(original_points.min(axis=0)-12).astype(int))
            upper=np.minimum(background.shape[1::-1],np.ceil(original_points.max(axis=0)+12).astype(int))
            removal=np.zeros(background.shape[:2],np.uint8)
            removal[lower[1]:upper[1],lower[0]:upper[0]]=255
            background=cv2.inpaint(background,removal,5,cv2.INPAINT_TELEA)
            background=cv2.resize(background,(width,height),interpolation=cv2.INTER_AREA)
            maps[background_key]=(matrix,distortion,source,background)
        matrix,distortion,source,background=maps[background_key]
        rgba=cv2.imread(str(renders/(str(name)+'.png')),cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.shape[2]!=4:raise ValueError('Expected RGBA render')
        rgba=cv2.remap(rgba,source[:,:,0],source[:,:,1],cv2.INTER_LINEAR)
        alpha=rgba[:,:,3:4].astype(float)/255
        image=np.clip(rgba[:,:,:3]*alpha+background*(1-alpha),0,255).astype(np.uint8)
        normalized=cv2.undistortPoints(labels['keypoint_xy'][index].reshape(-1,1,2),matrix,np.zeros_like(distortion)).reshape(-1,2)
        rays=np.c_[normalized,np.ones(len(normalized))]
        xy=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),matrix,distortion)[0].reshape(-1,2)
        distorted_values.append(xy)
        scale=min(640/image.shape[1],480/image.shape[0])
        left=(640-image.shape[1]*scale)/2;top=(480-image.shape[0]*scale)/2
        affine=np.array([[scale,0,left],[0,scale,top]])
        prepared=cv2.warpAffine(image,affine,(640,480))
        transformed.append(xy*scale+[left,top])
        cv2.imwrite(str(output/(str(name)+'.png')),prepared)
        rows.append({'id':str(name),'split':'synthetic_training','native_width':row['size'][0],
                     'native_height':row['size'][1],'frame_index':int(frame),'camera_id':camera})
        by_frame.setdefault(int(frame),{})[camera]=image
    np.savez_compressed(output/'input-labels.npz',keypoint_xy=np.array(transformed),
        label_valid=labels['label_valid'],feature_names=labels['feature_names'],
        object_to_camera_mm=labels['object_to_camera_mm'],image_names=labels['image_names'])
    (output/'input-manifest.json').write_text(json.dumps({'images':rows,'image_size':[640,480],
        'label_semantics':'Exact synthetic geometry with ray-tested visibility; real recorded background',
        'background_method':'Recorded training frames180,300,420; original boat projected envelope plus12px inpainted before compositing',
        'source_render_directory':str(renders)},indent=2))
    validate_prepared(root,output)
    grid_path=output/'synthetic-grid.mp4'
    encoder=subprocess.Popen(['C:/ProgramData/chocolatey/bin/ffmpeg.exe','-y','-loglevel','error',
        '-f','rawvideo','-pix_fmt','bgr24','-s','1288x640','-r','24','-i','-',
        '-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(grid_path)],stdin=subprocess.PIPE)
    try:
        for frame,views in sorted(by_frame.items()):
            portraits=[views[k] for k in sorted(views) if views[k].shape[0]>views[k].shape[1]]
            landscapes=[views[k] for k in sorted(views) if views[k].shape[0]<views[k].shape[1]]
            if len(portraits)!=2 or len(landscapes)!=2:raise ValueError('Expected two portrait and two landscape views')
            grid=np.hstack([*portraits,np.vstack([cv2.resize(image,(568,320)) for image in landscapes])])
            if frame==0:cv2.imwrite(str(output/'synthetic-preview.png'),grid)
            encoder.stdin.write(grid.tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait()!=0:raise RuntimeError('Synthetic video encoding failed')
    print(json.dumps({'images':len(rows),'frames':len(by_frame),'video':str(grid_path)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','renders','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();compose(args.root,args.renders,args.output)
