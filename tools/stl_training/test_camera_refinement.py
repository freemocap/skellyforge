import unittest
import numpy as np
from camera_refinement import refine_camera_pose
from silhouette_geometry import silhouette_depth,project_points


class CameraRefinementTests(unittest.TestCase):
    def fixture(self):
        vertices=np.array([[-12,-10,0],[13,-8,0],[7,12,0],[-8,15,0]],float)
        faces=np.array([[0,1,2],[0,2,3]])
        camera={'matrix':np.array([[140,0,48],[0,140,48],[0,0,1.]],float),
                'distortions':np.zeros(5),'rotation':np.eye(3),'translation':np.zeros(3)}
        pose=np.eye(4);pose[2,3]=100
        view={'camera':camera,'crop_origin':np.zeros(2),'crop_scale':1.}
        truth=pose.copy();truth[0,3]=2.
        target=np.isfinite(silhouette_depth(vertices,faces,truth[:3,:3],truth[:3,3],view))
        view.update(target=target,mask=target.astype(np.uint8)*255)
        return vertices,faces,pose,view

    def test_known_image_shift_improves_without_mutating_shared_pose(self):
        vertices,faces,pose,view=self.fixture();saved=pose.copy()
        refined,xy,report=refine_camera_pose(vertices,faces,vertices,pose,view,np.zeros(len(vertices),bool))
        self.assertGreater(report['after_iou'],report['before_iou']+.05)
        np.testing.assert_array_equal(pose,saved)
        np.testing.assert_allclose(xy,project_points(vertices,refined[:3,:3],refined[:3,3],view['camera'])[0])
        self.assertLessEqual(report['max_shift_pixels'],12.)

    def test_missing_mask_keeps_original(self):
        vertices,faces,pose,view=self.fixture();view['target'][:]=False;view['mask'][:]=0
        result,xy,report=refine_camera_pose(vertices,faces,vertices,pose,view,np.zeros(len(vertices),bool))
        np.testing.assert_array_equal(result,pose);self.assertFalse(report['accepted'])

    def test_perfect_projection_is_not_degraded(self):
        vertices,faces,pose,view=self.fixture()
        target=np.isfinite(silhouette_depth(vertices,faces,pose[:3,:3],pose[:3,3],view))
        view.update(target=target,mask=target.astype(np.uint8)*255)
        result,_,report=refine_camera_pose(vertices,faces,vertices,pose,view,np.zeros(len(vertices),bool))
        self.assertEqual(report['after_iou'],1.);np.testing.assert_array_equal(result,pose)


if __name__=='__main__':unittest.main()
