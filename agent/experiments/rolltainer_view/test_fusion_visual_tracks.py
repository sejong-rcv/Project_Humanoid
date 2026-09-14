import importlib.util
from pathlib import Path
import unittest
import numpy as np


class VisualTests(unittest.TestCase):
    def test_unambiguous_short_hand_motion_can_bridge_nonoverlapping_masks(self):
        path = Path(__file__).with_name('fusion_visual_tracks.py')
        spec = importlib.util.spec_from_file_location('fusion_visual_tracks',path)
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        tracker=m.HandMaskTracker()
        masks=np.zeros((2,480,640),bool);masks[0,180:240,100:120]=True;masks[1,180:240,400:420]=True
        det=dict(names=['gloved hand']*2,scores=[.9,.9],boxes=[[100,180,120,240],[400,180,420,240]])
        first=tracker.step(det,masks);left=next(k for k,t in first.items() if t['mask'][200,110])
        moved=masks.copy();moved[0]=False;moved[0,180:240,130:150]=True
        det['boxes'][0]=[130,180,150,240]
        second=tracker.step(det,moved)
        self.assertEqual(next(k for k,t in second.items() if t['age']==0 and t['mask'][200,140]),left)

    def test_hand_identity_follows_mask_not_detection_order_or_bbox_extent(self):
        path = Path(__file__).with_name('fusion_visual_tracks.py')
        spec = importlib.util.spec_from_file_location('fusion_visual_tracks', path)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        self.assertTrue(hasattr(m, 'HandMaskTracker'), 'Need explicit mask continuity for hands')
        tracker = m.HandMaskTracker()
        masks = np.zeros((2,480,640),bool)
        masks[0,180:300,100:150]=True; masks[1,180:300,300:350]=True
        det=dict(names=['gloved hand']*2,scores=[.9,.9],boxes=[[100,180,150,300],[300,180,350,300]])
        first=tracker.step(det,masks)
        left=next(k for k,t in first.items() if t['mask'][200,120])
        det['boxes']=[[250,130,400,350],[50,130,200,350]]
        second=tracker.step(det,masks[::-1])
        self.assertEqual(next(k for k,t in second.items() if t['mask'][200,120]),left)
        distant=np.zeros_like(masks[:1]); distant[0,20:60,550:600]=True
        third=tracker.step(dict(names=['gloved hand'],scores=[.9],boxes=[[550,20,600,60]]),distant)
        self.assertNotEqual(next(k for k,t in third.items() if t['age']==0),left)

    def test_exact_mask_identity_between_hands_and_freshness(self):
        path = Path(__file__).with_name('fusion_visual_tracks.py')
        self.assertTrue(path.exists(), 'Visual mask adapter not implemented')
        spec = importlib.util.spec_from_file_location('fusion_visual_tracks', path)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        tracker = m.VisualTracker()
        masks = np.zeros((4, 480, 640), bool)
        boxes = [[100,180,150,300], [300,180,350,300], [150,180,300,300], [450,50,600,170]]
        for mask, (x1,y1,x2,y2) in zip(masks,boxes): mask[y1:y2,x1:x2] = True
        det = dict(names=['gloved hand','gloved hand','cardboard box','cardboard box'], scores=[.9]*4, boxes=boxes)
        first = tracker.step(det,masks)
        selected = [c for c in first['candidates'] if c['between'] and max(c['gaps'])<=10]
        self.assertEqual(len(selected),1)
        box_id = selected[0]['id']
        second = tracker.step(det,masks)
        self.assertEqual([c['id'] for c in second['candidates'] if c['between']], [box_id])
        missing = tracker.step(dict(names=det['names'][:2],scores=[.9,.9],boxes=boxes[:2]),masks[:2])
        self.assertFalse(next(c for c in missing['candidates'] if c['id']==box_id)['fresh'])


if __name__ == '__main__': unittest.main()
