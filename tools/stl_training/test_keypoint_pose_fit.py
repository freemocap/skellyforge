import cv2
import numpy as np
from prepare_pose_comparison import fit_keypoint_pose


def test_rigid_pose_from_noisy_keypoints_rejects_outliers():
    rng=np.random.default_rng(3)
    points=rng.uniform(-30,30,(50,3))
    camera={'matrix':np.array([[900.,0,640],[0,900,360],[0,0,1]]),'distortions':np.zeros(5)}
    rotation=np.array([.2,-.3,.1]);translation=np.array([20.,30,900.])
    pixels=cv2.projectPoints(points,rotation,translation,camera['matrix'],camera['distortions'])[0].reshape(-1,2)
    predictions=np.column_stack((pixels+rng.normal(0,.2,pixels.shape),np.ones(50)))
    predictions[:8,:2]+=100
    pose,report=fit_keypoint_pose(points,predictions,camera)
    assert pose is not None and report['inliers']>=40
    np.testing.assert_allclose(pose[:3,3],translation,atol=2.)
    assert np.linalg.norm(pose[:3,:3]-cv2.Rodrigues(rotation)[0])<.02


def test_missing_keypoints_do_not_invent_pose():
    pose,report=fit_keypoint_pose(np.zeros((50,3)),np.zeros((50,3)),{})
    assert pose is None and report['reason']=='fewer_than_six_confident_keypoints'
