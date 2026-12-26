"""Choose the events for E2VID and run the network (called by e2vid_stage.py).

BACKGROUND
E2VID is a neural network that turns events into a grey image. It has a memory: the image
also depends on the windows it saw before. For every query we therefore start with an empty
memory, feed some earlier windows (warm-up) and then the window of the query itself. Only
the last image is kept.

PARTS
  plan_windows       chooses the warm-up windows and the query window, by number of events
                     or by duration. Near the start of a recording it uses fewer warm-up
                     windows if there is not enough earlier data.
  read_arrays        reads these events and removes those outside the sensor
  Runner             loads the network once and reconstructs one image per query
  patch_e2vid_repo   small fixes so that the original code works with current Python and
                     PyTorch versions. They are applied to a temporary copy; the downloaded
                     code is never changed.
  TIMERS_SOURCE      replacement for one file of E2VID, so it also runs without a GPU

NOTE
E2VID uses very general module names (utils, model, ...). If another library with the same
names is already loaded, the Runner stops and asks for a restart of Python.
"""
import argparse, contextlib, io, re, sys, types, shutil, tempfile
from pathlib import Path
import numpy as np

TIMERS_SOURCE = """import torch
import time

cuda_timers = {}
timers = {}


class CudaTimer:
    def __init__(self, timer_name=''):
        self.timer_name = timer_name
        self.use_cuda = torch.cuda.is_available()
        cuda_timers.setdefault(self.timer_name, [])
        if self.use_cuda:
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)

    def __enter__(self):
        if self.use_cuda:
            self.start.record()
        else:
            self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        if self.use_cuda:
            self.end.record()
            torch.cuda.synchronize()
            cuda_timers[self.timer_name].append(self.start.elapsed_time(self.end))
        else:
            cuda_timers[self.timer_name].append((time.perf_counter() - self.start) * 1000.0)


class Timer:
    def __init__(self, timer_name=''):
        self.timer_name = timer_name
        timers.setdefault(self.timer_name, [])

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        timers[self.timer_name].append((time.perf_counter() - self.start) * 1000.0)


def print_timing_info():
    pass
"""


def patch_e2vid_repo(E2VID_REPO):
    # 1) deprecated np.int
    for py in E2VID_REPO.rglob('*.py'):
        src = py.read_text()
        new = re.sub(r'\bnp\.int\b', 'int', src)
        if new != src:
            py.write_text(new)
    # 2) checkpoint loading for current PyTorch (also loads GPU-saved weights on CPU-only machines)
    f = E2VID_REPO / 'utils' / 'loading_utils.py'
    src = f.read_text()
    f.write_text(src.replace("raw_model = torch.load(path_to_model)",
                             "raw_model = torch.load(path_to_model, map_location='cpu', weights_only=False)"))
    # 3) timers that also work without CUDA
    (E2VID_REPO / 'utils' / 'timers.py').write_text(TIMERS_SOURCE)
    # 4) update_reconstruction() returns the final 8-bit image
    f = E2VID_REPO / 'image_reconstructor.py'
    src = f.read_text()
    if 'return out' not in src.split('def update_reconstruction')[1]:
        marker = "            self.image_display(out, events)\n"
        assert marker in src, "image_reconstructor.py differs from the expected version; cannot patch it."
        f.write_text(src.replace(marker, marker + "            return out\n"))


def plan_windows(ev, t_ref_s, settings):
    t = ev.s_to_raw(t_ref_s); K = settings['warmup_windows']
    out = dict(t_ref_raw=t, windows=[], warmup_used=0, status='skipped_out_of_range')
    if not ev.t0_raw <= t <= ev.t1_raw: return out
    if settings['window_mode']=='count':
        N=settings['n_events']; c=ev._search_raw(t,'right')
        a=c-N if settings['t_ref_mode']=='end' else c-N//2; b=a+N
        if a<0 or b>ev.n: return out
        k=min(K,a//N); bounds=[a-i*N for i in range(k,0,-1)]+[a,b]
    else:
        T=int(round(settings['t_ms']*1e-3*ev.scale))
        if T<=0: raise ValueError('Window rounds to zero ticks')
        a=t-T if settings['t_ref_mode']=='end' else t-T//2; b=a+T
        if a<ev.t0_raw or b>ev.t1_raw: return out
        k=int(min(K,(a-ev.t0_raw)//T)); bounds=[ev._search_raw(a-i*T,'right') for i in range(k,-1,-1)]+[ev._search_raw(b,'right')]
    out.update(windows=list(zip(bounds[:-1],bounds[1:])),warmup_used=k,status='ok'); return out

def read_arrays(ev, plan, width, height):
    first,last=plan['windows'][0][0],plan['windows'][-1][1]
    tb,xb,yb,pb=(v[first:last] for v in (ev.t,ev.x,ev.y,ev.p)); arrays=[]; dropped=0
    for a,b in plan['windows']:
        sl=slice(a-first,b-first); x,y,p=xb[sl],yb[sl],pb[sl]
        keep=(x>=0)&(y>=0)&(x<width)&(y<height); dropped+=int((~keep).sum())
        if not np.isin(p[keep],[0,1]).all(): raise ValueError('Expected polarity 0/1')
        arr=np.column_stack(((tb[sl][keep]-ev.t0_raw).astype(np.float64)/ev.scale,x[keep],y[keep],p[keep])).astype(np.float64)
        arrays.append(arr)
    return arrays,dropped

class Runner:
    def __init__(self, repo, weights, device, settings, width, height):
        import torch
        self.torch=torch; self.device=torch.device(device); self.settings=settings; self.width=width; self.height=height
        self.temp=tempfile.TemporaryDirectory(prefix='e2vid-patched-'); self.repo=Path(self.temp.name)/'repo'
        shutil.copytree(repo,self.repo,ignore=shutil.ignore_patterns('.git','__pycache__'))
        patch_e2vid_repo(self.repo)
        # E2VID uses generic top-level package names; reject collisions.
        for name in ('utils','options','model','image_reconstructor'):
            if name in sys.modules: raise RuntimeError('Restart runtime before E2VID: already imported '+name)
        sys.path.insert(0,str(self.repo))
        from utils.loading_utils import load_model
        from utils.inference_utils import events_to_voxel_grid, events_to_voxel_grid_pytorch
        from options.inference_options import set_inference_options
        from image_reconstructor import ImageReconstructor
        self.E2=types.SimpleNamespace(**{k:v for k,v in locals().items() if k in ('events_to_voxel_grid','events_to_voxel_grid_pytorch','set_inference_options','ImageReconstructor')})
        self.model=load_model(str(weights)).to(self.device).eval()
    def reconstruct(self, windows):
        E2=self.E2; torch=self.torch; s=self.settings
        parser=argparse.ArgumentParser(); E2.set_inference_options(parser)
        args=['--unsharp_mask_amount',str(s['unsharp_amount'])]
        if s['auto_hdr']: args.append('--auto_hdr')
        if s['flip_events']: args.append('--flip')
        opts=parser.parse_args(args); opts.use_gpu=self.device.type=='cuda'
        with contextlib.redirect_stdout(io.StringIO()):
            recon=E2.ImageReconstructor(self.model,self.height,self.width,self.model.num_bins,opts)
        out=None
        if not len(windows[-1]): raise ValueError('Empty query window')
        for arr in windows:
            # The recordings have short gaps without events. A warm-up window inside such a gap
            # has nothing to add to the memory of the network, so it is skipped.
            if not len(arr): continue
            tensor=E2.events_to_voxel_grid_pytorch(arr,self.model.num_bins,self.width,self.height,self.device) if opts.use_gpu else torch.from_numpy(E2.events_to_voxel_grid(arr,self.model.num_bins,self.width,self.height))
            out=recon.update_reconstruction(tensor,0,None)
        if out is None or out.shape!=(self.height,self.width) or out.dtype!=np.uint8: raise ValueError('Unexpected reconstructed image')
        return out
