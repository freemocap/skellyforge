import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from per_image_pose_dataset import camera_pose, crop_transform


def test_camera_conversion_preserves_distorted_image_projection():
    camera={'rotation':Rotation.from_rotvec([.2,-.1,.3]).as_matrix(),
            'translation':np.array([10.,-20.,800.]),
            'matrix':np.array([[900.,0,640.],[0,880.,360.],[0,0,1.]]),
            'distortions':np.array([.1,-.02,.001,-.001,0])}
    pose=np.eye(4);pose[:3,:3]=Rotation.from_rotvec([.3,.1,-.2]).as_matrix();pose[:3,3]=[20,40,30]
    points=np.random.default_rng(7).normal(size=(50,3))*20
    world=points@pose[:3,:3].T+pose[:3,3]
    expected=cv2.projectPoints(world,Rotation.from_matrix(camera['rotation']).as_rotvec(),camera['translation'],camera['matrix'],camera['distortions'])[0]
    actual_pose=camera_pose(pose,camera)
    actual=cv2.projectPoints(points,Rotation.from_matrix(actual_pose[:3,:3]).as_rotvec(),actual_pose[:3,3],camera['matrix'],camera['distortions'])[0]
    np.testing.assert_allclose(actual,expected,atol=1e-9)


def test_crop_intrinsics_preserve_projection_and_cover_object():
    mask=np.zeros((720,1280),np.uint8);mask[200:250,600:700]=255
    affine=crop_transform(mask)
    matrix=np.array([[900.,0,640.],[0,880.,360.],[0,0,1.]])
    points=np.array([[.1,.2,1.],[-.1,.3,2.]])
    native=points@matrix.T;native/=native[:,2:]
    cropped=points@(affine@matrix).T;cropped/=cropped[:,2:]
    np.testing.assert_allclose(cropped,native@affine.T)
    corners=np.array([[600,200,1],[699,249,1]])@affine.T
    assert (corners[:,:2]>0).all() and (corners[:,:2]<224).all()
