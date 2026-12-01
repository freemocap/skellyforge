"""Read-only visual evidence for automatic proposals; no annotation controls."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main(project,output):
    files=sorted(output.glob('event-*.npz'),key=lambda p:int(p.stem.split('-')[1]))
    if not files:
        raise ValueError('No pose results')
    selected=[files[i] for i in np.linspace(0,len(files)-1,min(6,len(files))).astype(int)]
    grid=np.zeros((len(selected)*240,4*320,3),np.uint8)
    for row,path in enumerate(selected):
        result=np.load(path);frame=int(result['frame_index'])
        for ci,camera in enumerate(result['camera_ids']):
            raw=cv2.imread(str(project/'datasets/registered-baseline-v001'/f'{camera}-{frame}.png'))
            xy=result['keypoint_xy'][ci];valid=result['label_valid'][ci]
            finite=np.isfinite(xy).all(-1)
            if finite.any():
                low=xy[finite].min(0)-25;high=xy[finite].max(0)+25
                x0,y0=np.maximum(low,0).astype(int);x1,y1=np.minimum(high,raw.shape[1::-1]).astype(int)
                if x1>x0 and y1>y0:
                    for point,accepted in zip(xy[finite],valid[finite]):
                        cv2.circle(raw,tuple(np.rint(point).astype(int)),2,(0,255,0) if accepted else (255,0,255),-1)
                    raw=raw[y0:y1,x0:x1]
            scale=min(320/raw.shape[1],210/raw.shape[0]);tile=cv2.resize(raw,None,fx=scale,fy=scale)
            y=row*240;x=ci*320;grid[y:y+tile.shape[0],x:x+tile.shape[1]]=tile
            text=f'{frame} {camera} IoU {result["view_iou"][ci]:.2f} labels {valid.sum()}'
            cv2.putText(grid,text,(x+3,y+230),0,.42,(240,240,240),1,cv2.LINE_AA)
    assert cv2.imwrite(str(output/'label-evidence.jpg'),grid)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();main(a.project,a.output)
