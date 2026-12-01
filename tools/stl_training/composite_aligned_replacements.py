"""Composite each rendered pose onto the exact image used to estimate it."""
import argparse
import json
from pathlib import Path
import subprocess
import shutil
import cv2
import numpy as np
from build_recording_labels import write_json, prepare_mask


def foreground_target(image, background, center=None):
    origin=np.array([0,0]);end=np.array([640,480])
    if center is not None:
        origin=np.maximum(0,np.floor(np.asarray(center)-65).astype(int))
        end=np.minimum([640,480],np.ceil(np.asarray(center)+65).astype(int))
    if np.any(end<=origin):return None
    crop=image[origin[1]:end[1],origin[0]:end[0]]
    backdrop=background[origin[1]:end[1],origin[0]:end[0]]
    target=prepare_mask(crop,None,backdrop)
    if target is None:
        target=prepare_mask(cv2.resize(crop,None,fx=2,fy=2),None,cv2.resize(backdrop,None,fx=2,fy=2))
        if target is not None:
            target['centroid']/=2
            target['mask']=cv2.resize(target['mask'],tuple(end-origin),interpolation=cv2.INTER_NEAREST)
    if target is not None:
        target['centroid']+=origin
        mask=np.zeros((480,640),np.uint8);mask[origin[1]:end[1],origin[0]:end[0]]=target['mask'];target['mask']=mask
    return target


def compose(inputs, preview_only=False):
    manifest=json.loads((inputs/'replacement-manifest.json').read_text())
    poses=np.load(inputs/'replacement-poses.npz')['object_to_camera_mm']
    output=inputs/'composites';output.mkdir(exist_ok=True)
    maps={};frames={};evidence=[];backgrounds={};world_centers={};review_alignment=[]
    projected=None
    if (inputs/'projected-keypoints.npz').exists():
        with np.load(inputs/'projected-keypoints.npz') as labels:
            projected=labels['keypoint_xy'].copy();feature_names=labels['feature_names'].copy()
    for index,row in enumerate(manifest['records']):
        if preview_only and row['purpose']!='review_only':continue
        original=cv2.imread(row['source_image'])
        if original is None:raise ValueError(row['source_image'])
        replacement=original.copy();available=np.isfinite(poses[index]).all()
        if available:
            render=cv2.imread(str(inputs/'renders'/(row['id']+'.png')),cv2.IMREAD_UNCHANGED)
            if render is None:raise ValueError('Render not ready: '+row['id'])
            camera_id=row['camera_id'];calibration=manifest['calibration'][camera_id]
            if camera_id not in maps:
                matrix=np.asarray(calibration['matrix'],float).copy();matrix[:2]*=.5
                width,height=np.asarray(calibration['size'])//2
                yy,xx=np.mgrid[:height,:width]
                grid=np.stack([xx,yy],-1).astype(np.float32)
                source=cv2.undistortPoints(grid.reshape(-1,1,2),matrix,np.asarray(calibration['distortions']),P=matrix).reshape(height,width,2)
                maps[camera_id]=source
            source=maps[camera_id]
            render=cv2.remap(render,source[:,:,0],source[:,:,1],cv2.INTER_LINEAR)
            scale,left,top=row['transform']
            affine=np.array([[scale*2,0,left],[0,scale*2,top]],float)
            prepared=cv2.warpAffine(render,affine,(640,480))
            if 'preview_duration_seconds' in manifest:
                # Review augmentation uses foreground evidence to avoid drift across sparse pose anchors.
                if camera_id not in backgrounds:
                    project=Path(manifest['training_inputs']).parents[2]
                    background=cv2.imread(str(project/'datasets/automatic-geometry-v001'/('background-'+camera_id+'.png')))
                    if background is None:raise ValueError('Missing foreground-reference background')
                    backgrounds[camera_id]=cv2.warpAffine(background,np.array([[scale,0,left],[0,scale,top]]),(640,480))
                expected=None
                camera_rotation=cv2.Rodrigues(np.array(calibration['rotation']))[0]
                if camera_id!='3e59' and row['frame_index'] in world_centers:
                    point=world_centers[row['frame_index']]
                    expected=cv2.projectPoints(point[None],np.array(calibration['rotation']),np.array(calibration['translation']),np.array(calibration['matrix']),np.array(calibration['distortions']))[0].reshape(2)*scale+[left,top]
                target=foreground_target(original,backgrounds[camera_id],expected)
                if target is None:
                    available=False;prepared[:,:,3]=0
                    target={'centroid':np.asarray(row['target_center']),'mask':np.zeros((480,640),np.uint8)}
                elif camera_id=='3e59':
                    native=(target['centroid']-[left,top])/scale
                    ray=cv2.undistortPoints(native.reshape(1,1,2),np.array(calibration['matrix']),np.array(calibration['distortions'])).reshape(2)
                    point=np.r_[ray,1.]*poses[index,2,3]
                    world_centers[row['frame_index']]=camera_rotation.T@(point-np.array(calibration['translation']))
                alpha_pixels=prepared[:,:,3].astype(float)
                yy,xx=np.indices(alpha_pixels.shape)
                center=np.array([(xx*alpha_pixels).sum(),(yy*alpha_pixels).sum()])/max(alpha_pixels.sum(),1.)
                shift=np.asarray(target['centroid'])-center
                prepared=cv2.warpAffine(prepared,np.array([[1.,0,shift[0]],[0,1.,shift[1]]]),(640,480))
                row['target_center']=target['centroid'].tolist()
                row['review_image_translation']=shift.tolist()
                if projected is not None:projected[index]+=shift
            alpha=prepared[:,:,3].astype(float)/255
            vicinity=cv2.dilate((alpha>.05).astype(np.uint8),np.ones((11,11),np.uint8))>0
            yellow=cv2.inRange(cv2.cvtColor(original,cv2.COLOR_BGR2HSV),np.array([15,70,40]),np.array([45,255,255]))>0
            removal=(vicinity & yellow).astype(np.uint8)*255
            if 'preview_duration_seconds' in manifest:
                removal=cv2.dilate(target['mask'],np.ones((3,3),np.uint8))
            background=cv2.inpaint(original,removal,3,cv2.INPAINT_TELEA)
            replacement=np.clip(prepared[:,:,:3]*alpha[:,:,None]+background*(1-alpha[:,:,None]),0,255).astype(np.uint8)
            evidence.append({'id':row['id'],'removed_pixels':int((removal>0).sum()),'rendered_pixels':int((alpha>.05).sum())})
        cv2.imwrite(str(output/(row['id']+'.png')),replacement)
        review_alignment.append({'id':row['id'],'replacement_available':bool(available),
            'target_center':row.get('target_center'),'image_translation':row.get('review_image_translation')})
        if row['purpose']=='review_only':
            display=replacement.copy()
            if not available:cv2.putText(display,'NO FIT - ORIGINAL FRAME',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,100,255),2)
            frames.setdefault(row['frame_index'],{})[row['camera_id']]=(original,display,row)
    if frames:
        def grid(views,which):
            portraits=[];landscapes=[]
            for camera,values in sorted(views.items()):
                image,record=values[which],values[2]
                width,height=manifest['calibration'][camera]['size'];scale,left,top=record['transform']
                crop=image[round(top):round(top+height*scale),round(left):round(left+width*scale)]
                if height>width:portraits.append(cv2.resize(crop,(180,320)))
                else:landscapes.append(cv2.resize(crop,(284,160)))
            return np.hstack([*portraits,np.vstack(landscapes)])
        indices=sorted(frames);stride=indices[1]-indices[0]
        rates=[r['video_fps'] for r in manifest['records'] if r['purpose']=='review_only']
        fps=manifest.get('preview_fps',float(np.median(rates))/stride)
        zoom_review='preview_duration_seconds' in manifest
        height=720 if zoom_review else 360
        video_pending=inputs/'aligned-review.pending.mp4'
        command=['C:/ProgramData/chocolatey/bin/ffmpeg.exe','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'1288x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(video_pending)]
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            for frame in indices:
                canvas=np.zeros((height,1288,3),np.uint8)
                canvas[40:360,:644]=grid(frames[frame],0);canvas[40:360,644:]=grid(frames[frame],1)
                title='SMOOTH ROTATION REPLACEMENT' if zoom_review else 'EXACT-FRAME RENDER REPLACEMENT'
                for x,title in [(8,'ORIGINAL'),(652,title)]:
                    cv2.putText(canvas,title+f' / frame {frame}',(x,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
                if zoom_review:
                    for camera_index,camera_id in enumerate(['3e59']):
                        values=frames[frame][camera_id];center=values[2]['target_center']
                        for which in (0,1):
                            crop=cv2.getRectSubPix(values[which],(192,96),tuple(map(float,center)))
                            x=which*644
                            canvas[394:714,x:x+644]=cv2.resize(crop,(644,320),interpolation=cv2.INTER_NEAREST)
                            label=camera_id+(' ORIGINAL' if which==0 else ' REPLACEMENT')
                            cv2.putText(canvas,label,(x+8,384),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                encoder.stdin.write(canvas.tobytes())
                if frame==indices[len(indices)//2]:cv2.imwrite(str(inputs/'aligned-review.png'),canvas)
        finally:
            encoder.stdin.close()
            if encoder.wait()!=0:raise RuntimeError('Video encoding failed')
        video_pending.replace(inputs/'aligned-review.mp4')
    write_json(inputs/'composite-report.json',{'images':len(evidence),'preview_frames':len(frames),
        'replacement_method':'Render alpha over exact source frame; local yellow pixels inpainted inside render vicinity',
        'limitations':'Human occlusion is not reconstructed; imperfect fits can leave remnants; inspect before training',
        'training_approval':False,'evidence':evidence})
    if projected is not None:
        np.savez_compressed(inputs/'review-image-keypoints.npz',keypoint_xy=projected,feature_names=feature_names,
                            replacement_available=np.array([r['replacement_available'] for r in review_alignment]))
        write_json(inputs/'review-image-alignment.json',{'records':review_alignment,
            'label_status':'Projected coordinates only; occlusion/visibility supervision must be generated before training'})
    if not preview_only:
        source=Path(manifest['training_inputs'])
        dataset=inputs/'synthetic-inputs'
        shutil.copytree(source,dataset)
        for row in manifest['records']:
            if row['purpose']=='training_candidate':
                if row['fit_error_native_pixels']>.01:
                    raise ValueError('Rendered pose does not preserve frozen labels')
                shutil.copyfile(output/(row['id']+'.png'),dataset/'images'/(row['id']+'.png'))
        if (dataset/'input-labels.npz').read_bytes()!=(source/'input-labels.npz').read_bytes():
            raise ValueError('Frozen labels changed')
        write_json(dataset/'replacement-provenance.json',{'source':str(source),
            'render_manifest':str(inputs/'replacement-manifest.json'),'labels_byte_identical':True,
            'replaced_training_images':sum(r['purpose']=='training_candidate' for r in manifest['records']),
            'validation_images':'Original real images, unchanged','training_approval':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--preview-only',action='store_true')
    a=p.parse_args();compose(a.inputs,a.preview_only)
