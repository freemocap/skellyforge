import unittest
import numpy as np
from silhouette_geometry import raster_depth,select_surface_features,centroid_position


class GeometryTests(unittest.TestCase):
    def test_motion_mask_rejects_static_yellow_background(self):
        import cv2
        from build_recording_labels import prepare_mask
        background=np.zeros((160,200,3),np.uint8)
        background[10:60,10:80]=(0,255,255)
        image=background.copy()
        cv2.circle(image,(145,110),15,(0,255,255),-1)
        result=prepare_mask(image,np.zeros((2,50,3)),background)
        np.testing.assert_allclose(result['centroid'],[145,110],atol=1)
        self.assertEqual(result['mask'][20,20],0)

    def test_depth_overlap_order(self):
        points=np.array([[1,1,10],[8,1,10],[1,8,10],[1,1,20],[8,1,20],[1,8,20]],float)
        faces=np.array([[0,1,2],[3,4,5]])
        a=raster_depth(points,faces,10)
        np.testing.assert_array_equal(a,raster_depth(points,faces[::-1],10))
        self.assertAlmostEqual(a[2,2],10.)
        self.assertTrue(np.isinf(a[9,9]))

    def test_feature_order_is_deterministic(self):
        values=np.random.default_rng(3).normal(size=(200,3))
        np.testing.assert_array_equal(select_surface_features(values),select_surface_features(values[::-1]))

    def test_calibrated_centroid(self):
        target=np.array([4.,7.,500.]);views=[]
        for x in [-100.,100.]:
            translation=np.array([-x,0.,0.])
            camera={'rotation':np.eye(3),'translation':translation,'matrix':np.eye(3),'distortions':np.zeros(5)}
            position=target+translation
            views.append({'camera':camera,'centroid':position[:2]/position[2]})
        np.testing.assert_allclose(centroid_position(views),target,atol=1e-8)


if __name__=='__main__':
    unittest.main()
