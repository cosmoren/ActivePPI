"""Sensor projection, seam handling and intensity-only updates."""
import sys
import tempfile
import json
import cv2
from PIL import Image
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from activeppi.lighting.calibrate_lighting import power_change, metrics, pixels
from activeppi.lighting.hemisphere_map import hemisphere_grid, locate_sources, project, stitch, match_project_lights


class HemisphereChecks(unittest.TestCase):
    def test_seam_source_and_uniform_background(self):
        rays=hemisphere_grid()
        az,el=np.radians([179,48])
        d=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
        rgb=np.full_like(rays,.3)
        valid=np.ones(rgb.shape[:2],bool)
        self.assertEqual(locate_sources(rgb,valid,rays,{},None,None),[])
        rgb[rays@d>np.cos(np.radians(4))]=1.
        src,=locate_sources(rgb,valid,rays,{},None,None)
        self.assertLess(abs(src['azimuth_deg']-179),.3)
        self.assertLess(abs(src['elevation_deg']-48),.3)
        self.assertAlmostEqual(src['near_clipped_fraction'],1.)

    def test_sensor_frame_to_map_and_source_bearings(self):
        # Two visible emitters of different colors in a single calibrated frame.
        K=np.array([[610,0,326],[0,610,245],[0,0,1]])
        t=np.radians(45)
        T=np.eye(4)
        T[:3,:3]=[[0,-np.sin(t),np.cos(t)],[1,0,0],[0,np.cos(t),np.sin(t)]]
        centers=[(180,145),(440,175)]
        raw=np.full((480,640,3),100,np.uint8)
        for xy,col in zip(centers,[(255,245,210),(190,235,255)]):
            cv2.circle(raw,xy,11,col,-1)
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            f=run/'observations/v'
            f.mkdir(parents=True)
            (run/'wrist-survey').mkdir()
            Image.fromarray(raw).save(f/'camera2.png')
            (f/'sensors.json').write_text(json.dumps({'base_from_camera':{'camera2':T.tolist()}}))
            info,_=stitch(run,{'v':{}},K,(12,12,627,284))
            self.assertFalse(info['complete'])
            self.assertEqual(len(info['sources']),2)
            for xy in centers:
                ray=T[:3,:3]@np.linalg.solve(K,[*xy,1])
                ray/=np.linalg.norm(ray)
                cosine=max(ray@src['direction_base'] for src in info['sources'])
                self.assertLess(np.degrees(np.arccos(np.clip(cosine,-1,1))),.5)
            hdr=cv2.imread(str(run/'wrist-survey/environment.hdr'),cv2.IMREAD_UNCHANGED)
            self.assertEqual(hdr.shape,(512,1024,3))
            self.assertFalse(hdr[256:].any())

    def test_unique_project_direction_and_ambiguous_priors(self):
        from pxr import Usd,UsdLux,UsdGeom
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'project.usda'
            stage=Usd.Stage.CreateNew(str(path))
            root='/World/Workcell/Lighting/'
            for name in ('Key','Other'):
                lamp=UsdLux.RectLight.Define(stage,root+name)
                UsdGeom.Xformable(lamp).AddTranslateOp().Set((1,0,1))
            UsdLux.DomeLight.Define(stage,root+'Dome')
            stage.GetRootLayer().Save()
            angular={'origin_base_m':[0,0,0],'sources':[dict(id='source-01',solid_angle_sr=.001,
                     direction_base=(np.array([1.,0,1])/np.sqrt(2)).tolist(),evidence=[])]}
            one,=match_project_lights(path,angular,['Key','Dome'])
            self.assertEqual(one['project_light'],'Key')
            two,=match_project_lights(path,angular,['Key','Other','Dome'])
            self.assertIsNone(two['project_light'])

    def test_projection_excludes_mount_and_backwards_rays(self):
        K=np.array([[600,0,320],[0,600,240],[0,0,1]])
        _,_,v=project(np.array([[0,0,1],[0,.4,1],[0,0,-1.]]),np.eye(3),K,(12,12,627,284))
        np.testing.assert_array_equal(v,[True,False,False])

    def test_optimizer_uses_sensor_self_mask_for_both_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            f=run/'observations/v'
            project=run/'trial/before/v'
            f.mkdir(parents=True)
            project.mkdir(parents=True)
            mask=np.zeros((480,640),np.uint8)
            mask[30:270,100:450]=255
            target=np.zeros((480,640,3),np.uint8)
            rendered=target.copy()
            rendered[mask==0]=250
            Image.fromarray(target).save(f/'camera2.png')
            Image.fromarray(rendered).save(project/'camera2.png')
            Image.fromarray(mask).save(f/'wrist-clear.png')
            self.assertEqual(metrics(project/'camera2.png',f/'camera2.png',clear_wrist=True)['mae'],0.)
            pred=pixels(run/'trial','before',['v'],clear_wrist=True,sensor_root=run)
            ref=pixels(run,'observations',['v'],clear_wrist=True)
            np.testing.assert_array_equal(pred,ref)

    def test_power_does_not_redefine_source_color(self):
        state={'a':dict(intensity=12.,color=[.4,.3,.1])}
        got=power_change(state,['a'],.5)
        self.assertEqual(got['a'],dict(intensity=6.,color=[.4,.3,.1]))
        self.assertEqual(state['a']['intensity'],12.)

if __name__=='__main__':
    unittest.main()
