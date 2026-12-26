"""Use the EI-Nexus network, which matches events directly with images (WP3).

WHAT THE PIPELINE USES FROM THIS FILE
  prepare_einexus_imports   makes the downloaded EI-Nexus code usable
  load_model                loads the network with its trained weights
  EventUndistorter          removes the lens distortion from event positions
  undistort_gray            same for an image
  MapImages                 loads and undistorts map images, and keeps them in memory
  event_mask                marks the pixels that received at least one event
The SuperPoint part of this network also extracts the features of the map images and of the
WP1 and WP2 queries.

FEASIBILITY TEST
select_pairs, match_pair, run_feasibility and summarize_window come from an early test. It
checked whether single event windows can be matched with single map images on EDS at all.
The final results do not use them.

HOW EVENTS ENTER THE NETWORK
The events of a window are sorted by time into 16 layers (a "voxel grid"), each with the
size of the sensor.

DETAILS
EI-Nexus (event <-> image matcher, Yi et al., WACV 2025) applied to EDS.

Building blocks
  * undistortion of events (per-pixel lookup table) and images, into a pinhole camera with the ORIGINAL intrinsics
    (SuperPoint / the event extractor were trained on rectified data);
  * event window -> 16-bin voxel grid + event mask (the upstream `events_to_voxel_grid` is used as is);
  * map images -> uint8 gray, undistorted; a FRESH float tensor per call (the image extractor divides its input by 255
    in place, so a reused tensor would get darker and darker);
  * pair selection for the feasibility test (nearest map frames by ground-truth position, viewing direction within
    40 deg, baseline >= 5 cm) and the ground-truth relative pose T_0to1 (event camera -> map camera);
  * a runner that scores event-window -> map-image pairs with the upstream `RelativePoseEstimation` (RPE@5/10/20),
    exactly the metric of the EI-Nexus MVSEC-RPE benchmark.

Heavy imports (torch, the EI-Nexus repo) happen inside functions, so the CPU parts import without them.

Conventions (checked against the upstream code)
  * model(events_rep [B,16,H,W], image [B,1,H,W] in 0..255, events_mask [B,1,H,W] bool) -> (event_feats, image_feats, matches)
  * matched_kpts0 / matched_kpts1 are (N,3) with columns in the extractor's `ordering` ('yx' for SP_LG), 3rd = score;
  * RPE.update_one(matched0, matched1, K0, K1, T_0to1): camera 0 = events, camera 1 = image, T_0to1 maps points of
    camera 0 to camera 1; pose error = max(rotation error, translation-direction error) in degrees (sign of t ignored).
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

from . import evaluate
from .data import Calibration, Camera, EventStore, GroundTruth
from .events import Window, WindowSpec, read_window, window_indices

DEFAULT_WINDOWS = (
    WindowSpec('time', 33.0, 'center'),       # ~ MVSEC training density (1.5 events/pixel) at the mean EDS event rate
    WindowSpec('count', 470_000, 'center'),   # the same density as an event count (137k events at 346x260 -> 470k at 640x480)
    WindowSpec('time', 33.0, 'end'),          # causal window, as in the EI-Nexus training data
)


# --------------------------------------------------------------------------------------
# Undistortion
# --------------------------------------------------------------------------------------


class EventUndistorter:
    """Maps event pixels to undistorted pinhole coordinates (same K) with a per-pixel lookup table."""

    def __init__(self, cam: Camera):
        self.cam = cam
        W, H = cam.width, cam.height
        xs, ys = np.meshgrid(np.arange(W), np.arange(H))
        pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64).reshape(-1, 1, 2)
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 40, 1e-10)
        try:
            und = cv2.undistortPointsIter(pts, cam.K, cam.dist, None, cam.K, crit)
        except AttributeError:                                  # very old/new OpenCV without the Iter variant
            und = cv2.undistortPoints(pts, cam.K, cam.dist, P=cam.K)
        und = und.reshape(H, W, 2)
        self.lut_x = und[..., 0].astype(np.float32)
        self.lut_y = und[..., 1].astype(np.float32)
        self.size = (W, H)
        self.K = cam.K

    def __call__(self, x, y):
        W, H = self.size
        xi = np.clip(np.asarray(x).astype(np.int64), 0, W - 1)
        yi = np.clip(np.asarray(y).astype(np.int64), 0, H - 1)
        return self.lut_x[yi, xi], self.lut_y[yi, xi]


def undistort_gray(gray: np.ndarray, cam: Camera) -> np.ndarray:
    """Undistort an image into the pinhole camera with the same K (black where the source is missing)."""
    mx, my = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, cam.K, (cam.width, cam.height), cv2.CV_32FC1)
    return cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class MapImages:
    """Undistorted uint8 gray map images (frame camera), cached by name."""

    def __init__(self, images_dir, cam: Camera):
        self.dir, self.cam = Path(images_dir), cam
        self._mx, self._my = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, cam.K, (cam.width, cam.height), cv2.CV_32FC1)
        self._cache: dict = {}

    def get(self, name: str) -> np.ndarray:
        if name not in self._cache:
            g = cv2.imread(str(self.dir / name), cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise FileNotFoundError(self.dir / name)
            self._cache[name] = cv2.remap(g, self._mx, self._my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return self._cache[name]


# --------------------------------------------------------------------------------------
# Event window -> model input
# --------------------------------------------------------------------------------------


def event_mask(xu: np.ndarray, yu: np.ndarray, W: int, H: int) -> np.ndarray:
    """Boolean (H, W): pixel received at least one (undistorted, rounded) event.
    Vectorized equivalent of upstream `draw_events_accumulation_image(...) > 0` (which also uses a Python loop)."""
    xi, yi = np.round(xu).astype(np.int64), np.round(yu).astype(np.int64)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    return (np.bincount(yi[ok] * W + xi[ok], minlength=H * W).reshape(H, W) > 0)


def build_event_input(ev: dict, undist: EventUndistorter, voxel_fn, bins: int = 16):
    """(voxel grid float32 [bins,H,W] as numpy-able torch tensor, mask bool [H,W], undistorted x, y).

    voxel_fn = upstream events_to_voxel_grid(events: dict(x, y, t, p), (bins, H, W)). It normalises time inside the window
    and standardises the non-zero voxels, so only the events of the window matter (not its length in seconds).
    """
    W, H = undist.size
    xu, yu = undist(ev['x'], ev['y'])
    events = {'x': xu.astype(np.float32), 'y': yu.astype(np.float32), 't': np.asarray(ev['t_s'], dtype=np.float64),
              'p': np.asarray(ev['p']).astype(np.float32)}
    rep = voxel_fn(events, (bins, H, W))
    return rep, event_mask(xu, yu, W, H), xu, yu


def render_events(xu, yu, p, W: int, H: int) -> np.ndarray:
    """BGR uint8 visualisation (positive red, negative blue) of undistorted events."""
    img = np.zeros((H, W, 3), np.uint8)
    xi, yi = np.round(xu).astype(np.int64), np.round(yu).astype(np.int64)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    pos = np.asarray(p) > 0
    img[yi[ok & ~pos], xi[ok & ~pos]] = (255, 130, 45)
    img[yi[ok & pos], xi[ok & pos]] = (50, 50, 230)
    return img


# --------------------------------------------------------------------------------------
# Geometry and pairs
# --------------------------------------------------------------------------------------


def camera_pose_Twc(gt: GroundTruth, calib: Calibration, t_s: float, camera: str, R_corr=None) -> np.ndarray:
    """4x4 camera-to-world pose of `camera` at t_s (ground truth, optional constant rotation correction)."""
    c, R, _ = evaluate.gt_pose(gt, calib, t_s, camera, R_corr)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c
    return T


def relative_pose_0to1(T_wc_0: np.ndarray, T_wc_1: np.ndarray) -> np.ndarray:
    """T_0to1 with X_cam1 = T_0to1 @ X_cam0 (camera 0 = events/query, camera 1 = map image)."""
    return np.linalg.inv(T_wc_1) @ T_wc_0


def select_pairs(queries: pd.DataFrame, map_frames: pd.DataFrame, gt: GroundTruth, calib: Calibration, R_corr=None,
                 k: int = 3, min_baseline_m: float = 0.05, max_view_angle_deg: float = 40.0) -> pd.DataFrame:
    """For each query the k nearest map frames (by ground-truth camera position) with
    baseline >= min_baseline_m and angle between viewing directions <= max_view_angle_deg.

    Columns: query_name, map_name, baseline_m, view_angle_deg, rel_rot_deg, status ('ok' | 'no_pair'), T_0to1 (4x4, not for CSV).
    A query without any valid partner gets one row with status 'no_pair'.
    """
    mp = []
    for r in map_frames.to_dict('records'):
        if not gt.contains(r['t_ref_s']):
            continue
        mp.append((r['name'], camera_pose_Twc(gt, calib, r['t_ref_s'], 'frame', R_corr)))
    centers = np.stack([T[:3, 3] for _, T in mp])
    zaxes = np.stack([T[:3, 2] for _, T in mp])
    rows = []
    for q in queries.to_dict('records'):
        Tq = camera_pose_Twc(gt, calib, q['t_ref_s'], 'event', R_corr)
        d = np.linalg.norm(centers - Tq[:3, 3], axis=1)
        cosang = np.clip(zaxes @ Tq[:3, 2], -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        ok = np.where((d >= min_baseline_m) & (ang <= max_view_angle_deg))[0]
        ok = ok[np.argsort(d[ok])][:k]
        if len(ok) == 0:
            rows.append({'query_name': q['name'], 'map_name': None, 'baseline_m': np.nan, 'view_angle_deg': np.nan,
                         'rel_rot_deg': np.nan, 'status': 'no_pair', 'T_0to1': None})
            continue
        for j in ok:
            T01 = relative_pose_0to1(Tq, mp[j][1])
            rows.append({'query_name': q['name'], 'map_name': mp[j][0], 'baseline_m': float(d[j]),
                         'view_angle_deg': float(ang[j]),
                         'rel_rot_deg': float(np.degrees(Rot.from_matrix(T01[:3, :3]).magnitude())),
                         'status': 'ok', 'T_0to1': T01})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# EI-Nexus repo + model (needs torch and the cloned repo)
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def _chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def prepare_einexus_imports(repo_dir) -> dict:
    """Make the cloned EI-Nexus repo importable (same workarounds as the MVSEC benchmark notebook) and return the pieces
    we use: EIM, events_to_voxel_grid, RelativePoseEstimation, setup, OmegaConf, torch.

    Workarounds: numpy 2.x lacks np.trapz; the repo's `datasets/` has no __init__ and would be shadowed by the Hugging Face
    `datasets` package; the SiLK extractor is stubbed (it drags in many unused dependencies); wandb is stubbed."""
    repo_dir = str(Path(repo_dir).resolve())
    if not hasattr(np, 'trapz') and hasattr(np, 'trapezoid'):
        np.trapz = np.trapezoid
    import torch
    from omegaconf import OmegaConf

    if repo_dir in sys.path:
        sys.path.remove(repo_dir)
    sys.path.insert(0, repo_dir)
    os.environ.setdefault('WANDB_MODE', 'disabled')
    # Check sys.modules first: find_spec raises an error if our own stub is already loaded.
    if 'wandb' not in sys.modules and importlib.util.find_spec('wandb') is None:
        sys.modules['wandb'] = types.ModuleType('wandb')

    silk = 'core.modules.image_extractors.silk_extractor'
    if silk not in sys.modules:
        stub = types.ModuleType(silk)

        class SiLKModel:  # noqa: D401
            def __init__(self, *a, **k):
                raise RuntimeError('SiLK is disabled (stubbed): use the SuperPoint configs')

        stub.SiLKModel = SiLKModel
        sys.modules[silk] = stub

    ds_dir = os.path.join(repo_dir, 'datasets')
    existing = sys.modules.get('datasets')
    paths = [os.path.abspath(p) for p in (getattr(existing, '__path__', None) or [])]
    if existing is None or os.path.abspath(ds_dir) not in paths:
        for k in [k for k in sys.modules if k == 'datasets' or k.startswith('datasets.')]:
            del sys.modules[k]
        spec = importlib.machinery.ModuleSpec('datasets', loader=None, is_package=True)
        spec.submodule_search_locations = [ds_dir]
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [ds_dir]
        sys.modules['datasets'] = pkg
        importlib.invalidate_caches()

    with _chdir(repo_dir):
        from core.metrics.matching_metrics import RelativePoseEstimation
        from core.modules.EIM import EIM
        from datasets.representations import events_to_voxel_grid
        from utils.common import setup
    return {'torch': torch, 'OmegaConf': OmegaConf, 'EIM': EIM, 'events_to_voxel_grid': events_to_voxel_grid,
            'RelativePoseEstimation': RelativePoseEstimation, 'setup': setup, 'repo_dir': repo_dir}


def load_model(ns: dict, ckpt_path, config: str = 'configs/model/SP_LG.yaml', device: str = 'cuda'):
    """EIM model with a released checkpoint (Stage 2 = event extractor + LightGlue, for different-time matching)."""
    torch = ns['torch']
    with _chdir(ns['repo_dir']):
        model = ns['EIM'](ns['OmegaConf'].load(config), device)
    try:
        sd = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    except Exception:
        sd = torch.load(str(ckpt_path), map_location=device, weights_only=False)   # verified release file
    inc = model.load_state_dict(sd, strict=False)
    model.eval()
    info = {'ckpt': str(ckpt_path), 'n_keys': len(sd), 'missing': len(inc.missing_keys), 'unexpected': len(inc.unexpected_keys)}
    if inc.missing_keys or inc.unexpected_keys:
        print('[WARN] checkpoint keys: missing', inc.missing_keys[:5], 'unexpected', inc.unexpected_keys[:5])
    return model, info


def to_xy(kpts, ordering: str) -> np.ndarray:
    a = kpts.detach().cpu().numpy() if hasattr(kpts, 'detach') else np.asarray(kpts)
    if a.size == 0:
        return np.zeros((0, 2), np.float32)
    a = a[:, :2].astype(np.float32)
    return a[:, ::-1].copy() if ordering == 'yx' else a


def match_pair(model, ns: dict, rep, mask, gray_u8: np.ndarray, device: str = 'cuda') -> dict:
    """One event window against one map image. Inputs are cloned/created fresh because the extractors may modify them."""
    torch = ns['torch']
    img = torch.from_numpy(gray_u8.astype(np.float32))[None, None].to(device)       # fresh: divided by 255 in place
    r, m = rep.clone().to(device), mask.clone().to(device)
    with torch.no_grad():
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ef, imf, matches = model(r, img, m)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
    ordering = model.event_extractor.extractor.ordering
    m0, m1 = matches['matched_kpts0'][0], matches['matched_kpts1'][0]
    return {'m0': m0, 'm1': m1, 'ordering': ordering, 'n_kpts_event': int(len(ef['sparse_positions'][0])),
            'n_kpts_image': int(len(imf['sparse_positions'][0])), 'n_matches': int(len(m0)), 'infer_ms': ms,
            'kpts_event_xy': to_xy(ef['sparse_positions'][0], ordering), 'kpts_image_xy': to_xy(imf['sparse_positions'][0], ordering)}


def _draw_pair(ev_img, map_gray, m0_xy, m1_xy, title: str, path):
    H, W = map_gray.shape[:2]
    left = ev_img.copy()
    right = cv2.cvtColor(map_gray, cv2.COLOR_GRAY2BGR)
    canvas = np.hstack([left, right])
    for (x0, y0), (x1, y1) in zip(m0_xy, m1_xy):
        cv2.line(canvas, (int(round(x0)), int(round(y0))), (int(round(x1)) + W, int(round(y1))), (102, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


# --------------------------------------------------------------------------------------
# Feasibility run
# --------------------------------------------------------------------------------------

PAIR_COLUMNS = ['window', 'query_name', 'map_name', 'status', 'baseline_m', 'view_angle_deg', 'rel_rot_deg', 'n_events',
                'win_start_s', 'win_end_s', 'win_ms', 'n_kpts_event', 'n_kpts_image', 'n_matches',
                'RPE_R_errs', 'RPE_t_errs', 'RPE_pose_errs', 'RPE_inliers', 'infer_ms']


def run_feasibility(model, ns: dict, store: EventStore, calib: Calibration, queries: pd.DataFrame, pairs: pd.DataFrame,
                    map_images: MapImages, windows: Sequence[WindowSpec] = DEFAULT_WINDOWS, *, bins: int = 16,
                    min_events: int = 1000, device: str = 'cuda', fig_dir=None, n_figs: int = 6, progress=None):
    """Score (event window, map image) pairs with the upstream relative-pose metric.

    Returns (per_pair DataFrame, summary DataFrame). Pairs skipped for too few events / no partner count as misses in the
    ratios over ALL selected pairs and are excluded in the ratios over ATTEMPTED pairs.
    """
    torch = ns['torch']
    ev_cam, fr_cam = calib.camera('event'), calib.camera('frame')
    undist = EventUndistorter(ev_cam)
    K0 = torch.from_numpy(ev_cam.K.astype(np.float32))
    K1 = torch.from_numpy(fr_cam.K.astype(np.float32))
    t_ref = queries.set_index('name')['t_ref_s']
    W, H = undist.size
    rows, summ = [], []
    if fig_dir is not None:
        Path(fig_dir).mkdir(parents=True, exist_ok=True)
    it = progress or (lambda x, **k: x)

    for spec in windows:
        rpe = ns['RelativePoseEstimation']('RPE', pose_thresh=[5, 10, 20])
        fig_done = 0
        rows_w = []
        for qname, grp in it(list(pairs.groupby('query_name', sort=False)), desc=spec.label):
            w = window_indices(store, float(t_ref[qname]), spec, min_events)
            base = {'window': spec.label, 'query_name': qname, 'n_events': w.n_events, 'win_start_s': w.t_start_s,
                    'win_end_s': w.t_end_s, 'win_ms': w.duration_ms if w.status != 'skipped_out_of_range' else np.nan}
            usable = [r for r in grp.to_dict('records') if r['status'] == 'ok']
            if not usable:
                rows_w.append({**base, 'map_name': None, 'status': 'no_pair'})
                continue
            if w.status == 'ok':
                ev = read_window(store, w)
                if not ev['t_s'][-1] > ev['t_s'][0]:
                    w.status = 'skipped_few_events'
            if w.status != 'ok':
                for r in usable:
                    rows_w.append({**base, 'map_name': r['map_name'], 'status': w.status, 'baseline_m': r['baseline_m'],
                                   'view_angle_deg': r['view_angle_deg'], 'rel_rot_deg': r['rel_rot_deg']})
                continue
            rep, mask, xu, yu = build_event_input(ev, undist, ns['events_to_voxel_grid'], bins)
            mask_t = torch.from_numpy(mask)[None, None]
            rep_t = rep[None] if rep.dim() == 3 else rep
            ev_img = render_events(xu, yu, ev['p'], W, H) if fig_dir is not None else None
            for r in usable:
                gray = map_images.get(r['map_name'])
                out = match_pair(model, ns, rep_t, mask_t, gray, device)
                res = rpe.update_one(out['m0'], out['m1'], K0, K1, torch.from_numpy(r['T_0to1'].astype(np.float32)))
                row = {**base, 'map_name': r['map_name'], 'status': 'ok', 'baseline_m': r['baseline_m'],
                       'view_angle_deg': r['view_angle_deg'], 'rel_rot_deg': r['rel_rot_deg'],
                       'n_kpts_event': out['n_kpts_event'], 'n_kpts_image': out['n_kpts_image'], 'n_matches': out['n_matches'],
                       'RPE_R_errs': float(res['RPE_R_errs']), 'RPE_t_errs': float(res['RPE_t_errs']),
                       'RPE_pose_errs': float(res['RPE_pose_errs']), 'RPE_inliers': float(res['RPE_inliers']),
                       'infer_ms': out['infer_ms']}
                rows_w.append(row)
                if fig_dir is not None and fig_done < n_figs:
                    t = (f"{spec.label} | {qname[6:-4]} -> {r['map_name'][6:-4]} | matches {out['n_matches']} | "
                         f"pose err {row['RPE_pose_errs']:.1f} deg")
                    _draw_pair(ev_img, gray, to_xy(out['m0'], out['ordering']), to_xy(out['m1'], out['ordering']), t,
                               Path(fig_dir) / f"{spec.label}_{qname[6:-4]}_{r['map_name'][6:-4]}.png")
                    fig_done += 1
        rows += rows_w
        dfw = pd.DataFrame(rows_w)
        summ.append(summarize_window(spec, dfw, rpe))
    per_pair = pd.DataFrame(rows)
    for c in PAIR_COLUMNS:
        if c not in per_pair:
            per_pair[c] = np.nan
    return per_pair[PAIR_COLUMNS], pd.DataFrame(summ)


def summarize_window(spec: WindowSpec, dfw: pd.DataFrame, rpe=None) -> dict:
    """Ratios of pairs with pose error <= 5/10/20 deg, over all selected pairs and over attempted ones, plus per-query best."""
    sel = dfw[dfw['status'] != 'no_pair']
    att = sel[sel['status'] == 'ok']
    out = {'window': spec.label, 'n_queries': int(dfw['query_name'].nunique()),
           'n_pairs_selected': int(len(sel)), 'n_pairs_attempted': int(len(att)),
           'n_skipped': int(len(sel) - len(att)), 'n_pose_failed': int((~np.isfinite(att['RPE_pose_errs'])).sum()),
           'median_events': float(sel['n_events'].median()) if len(sel) else np.nan,
           'median_win_ms': float(sel['win_ms'].median()) if len(sel) else np.nan,
           'median_matches': float(att['n_matches'].median()) if len(att) else np.nan,
           'median_kpts_event': float(att['n_kpts_event'].median()) if len(att) else np.nan}
    for th in (5, 10, 20):
        e = att['RPE_pose_errs'].to_numpy(dtype=float)
        out[f'RPE@{th}_all'] = float((e <= th).sum() / max(len(sel), 1))
        out[f'RPE@{th}_attempted'] = float((e <= th).mean()) if len(att) else np.nan
        best = att.groupby('query_name')['RPE_pose_errs'].min()
        out[f'queries_best<={th}'] = float((best <= th).sum() / max(dfw['query_name'].nunique(), 1))
    fin = att['RPE_pose_errs'][np.isfinite(att['RPE_pose_errs'])]
    out['median_pose_err_deg'] = float(fin.median()) if len(fin) else np.nan
    if rpe is not None:
        try:
            for k, v in rpe.compute_all_auc().items():
                out[f'RPE@{k}_auc'] = float(v)
        except Exception:
            pass
    return out
