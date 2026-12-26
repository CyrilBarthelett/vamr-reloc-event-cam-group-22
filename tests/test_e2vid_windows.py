"""Test for the events that E2VID receives for a query (e2vid.py).

CHECKS
  * windows by number of events and by duration, centered on or ending at the query time
  * warm-up windows directly follow each other and end where the query window starts
  * fewer warm-up windows are used near the start of a recording
  * a query too close to the start is skipped
  * the events have the right times
  * warm-up windows without events are skipped, an empty query window is refused

WHY IT MATTERS
Experiments E02, E03 and E07 change exactly these settings. The network itself is not run
here.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_e2vid_windows.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest,tempfile,types
from pathlib import Path
import numpy as np,h5py
from reloc.data import EventStore
from reloc.e2vid import plan_windows,read_arrays,Runner
class Phase5(unittest.TestCase):
    def test_windows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'events.h5'
            with h5py.File(p,'w') as f:
                for k,v in dict(t=np.arange(100)*1000,x=np.zeros(100),y=np.zeros(100),p=np.arange(100)%2).items(): f[k]=v
            with EventStore(p,time_unit='us',index_step=8) as ev:
                s=dict(window_mode='count',n_events=10,t_ref_mode='center',warmup_windows=2)
                plan=plan_windows(ev,.049,s); self.assertEqual(plan['windows'],[(25,35),(35,45),(45,55)])
                arr,dropped=read_arrays(ev,plan,640,480); self.assertEqual(dropped,0); np.testing.assert_allclose(arr[-1][:,0],np.arange(45,55)/1000)
                s['t_ref_mode']='end'; self.assertEqual(plan_windows(ev,.049,s)['windows'][-1],(40,50))
                s.update(window_mode='time',t_ms=10); self.assertEqual(plan_windows(ev,.049,s)['windows'][-1],(40,50))
                s['t_ref_mode']='center'; self.assertEqual(plan_windows(ev,.049,s)['windows'][-1],(45,55))
                self.assertEqual(plan_windows(ev,0,s)['status'],'skipped_out_of_range')
                self.assertEqual(plan_windows(ev,.009,s)['warmup_used'],0)
    def test_empty_windows(self):
        fed=[]
        class FakeNetwork:
            def __init__(self,*args): pass
            def update_reconstruction(self,tensor,*args): fed.append(tensor); return np.zeros((2,3),np.uint8)
        def options(parser):
            parser.add_argument('--unsharp_mask_amount'); parser.add_argument('--auto_hdr',action='store_true'); parser.add_argument('--flip',action='store_true')
        r=Runner.__new__(Runner); r.height,r.width=2,3; r.device=types.SimpleNamespace(type='cpu'); r.model=types.SimpleNamespace(num_bins=5)
        r.settings=dict(unsharp_amount=.3,auto_hdr=True,flip_events=False); r.torch=types.SimpleNamespace(from_numpy=lambda a:a)
        r.E2=types.SimpleNamespace(set_inference_options=options,ImageReconstructor=FakeNetwork,events_to_voxel_grid=lambda a,*args:len(a))
        full,empty=np.ones((4,4)),np.empty((0,4))
        self.assertEqual(r.reconstruct([full,empty,full[:2]]).shape,(2,3)); self.assertEqual(fed,[4,2])
        with self.assertRaises(ValueError): r.reconstruct([full,empty])
