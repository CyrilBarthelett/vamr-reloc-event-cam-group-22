"""Tests for pipeline step 1: reading a scene, event windows and the split.

CHECKS
  * a complete preparation of a tiny artificial scene: the right images become queries, the
    result is reused, and another map_step gives a new result
  * searching events by time is exact, also when several events have the same time
  * windows by number of events and by duration contain the right events
  * a changed events file is copied again, even if its size is the same
  * positions and rotations of the ground truth are interpolated correctly

WHY IT MATTERS
All methods share this step. An error here would shift every query in time.

RUN IT (from the project folder)
  PYTHONPATH=src python -m unittest discover -s tests -p test_scene_preparation.py
In PowerShell, first run: $env:PYTHONPATH = 'src'
It uses small made-up data: no dataset, GPU or saved results are needed.
"""
import unittest,tempfile,shutil,copy
from pathlib import Path
import numpy as np, pandas as pd,h5py
from reloc.config import load_config
from reloc.data import EventStore,copy_events_local,GroundTruth
from reloc.events import WindowSpec,window_indices
from reloc.prepare import prepare_scene,REQUIRED
from reloc.split import make_split
ROOT=Path(__file__).resolve().parents[1]
class Phase2(unittest.TestCase):
    def test_stage(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); c=load_config(ROOT); c['paths']['artifact_root']=str(p/'artifacts'); c['paths']['cache_root']=str(p/'cache'); im=p/'images'; im.mkdir()
            times=np.arange(21)*.1+100
            f=p/'timestamps'; f.write_text(''.join(f'{i:010d} {v:.6f} 10 0 frame_{i:010d}.png\n' for i,v in enumerate(times)))
            for i in range(21): (im/f'frame_{i:010d}.png').touch()
            gt=p/'gt'; np.savetxt(gt,[[99,0,0,0,0,0,0,1],[103,4,0,0,0,0,0,1]])
            ev=p/'events.h5'; ticks=np.arange(99000000,103000001,1000)
            with h5py.File(ev,'w') as h:
                h['t']=ticks
                for k in 'xyp': h[k]=np.zeros(len(ticks),dtype='u1')
            c['paths']['files']={k:str(v) for k,v in dict(frame_timestamps=f,ground_truth=gt,events=ev,images_dir=im).items()}; c['experiment']['split'].update(map_step=4,min_history_s=.1,min_future_s=.1)
            out=prepare_scene(c); self.assertTrue(all((out/k).exists() for k in REQUIRED)); self.assertEqual(out,prepare_scene(c)); q=pd.read_csv(out/'queries.csv',comment='#'); self.assertEqual(q.frame_id.tolist(),[2,6,10,14,18]); self.assertAlmostEqual(q.t_ref_s.iloc[0],100.205)
            c['experiment']['split']['map_step']=5; self.assertNotEqual(out,prepare_scene(c))
    def test_event_boundaries(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'e.h5'; ticks=np.array([1000000,1001000,1001000,1001000,1002000,1003000,1004000])
            with h5py.File(p,'w') as h:
                h['t']=ticks
                for k in 'xyp': h[k]=np.zeros(len(ticks))
            with EventStore(p,time_unit='us',index_step=2,index_cache_dir=Path(t)/'idx') as e:
                for tick in range(999000,1006000,1000):
                    for side in ('left','right'): self.assertEqual(e.index_at_time(tick/1e6,side),np.searchsorted(ticks,tick,side=side))
                w=window_indices(e,1.002,WindowSpec('count',4,'center'),min_events=1); self.assertEqual((w.a,w.b),(3,7))
                w=window_indices(e,1.002,WindowSpec('time',2,'center'),min_events=1); self.assertEqual((w.a,w.b),(4,6))
    def test_cache_same_size(self):
        with tempfile.TemporaryDirectory() as t:
            a=Path(t)/'a'; b=Path(t)/'b'; a.write_bytes(b'abc'); copy_events_local(a,b); a.write_bytes(b'def'); copy_events_local(a,b); self.assertEqual(b.read_bytes(),b'def')
    def test_gt(self):
        g=GroundTruth(np.array([0,2]),np.array([[0,0,0],[2,0,0]]),np.array([[0,0,0,1],[0,0,1,0]])); self.assertAlmostEqual(g.T_wc(1)[0,3],1); self.assertAlmostEqual(g.T_wc(1)[1,0],1)
if __name__=='__main__': unittest.main()
