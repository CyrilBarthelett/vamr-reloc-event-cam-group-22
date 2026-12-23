"""Compare estimated poses with the ground truth and compute the metrics.

WHAT IS MEASURED
  position error   distance to the true camera position, in metres
  rotation error   angle to the true viewing direction, in degrees
  recall           share of ALL queries within both limits: 10 cm and 3 degrees, 25 cm and
                   5 degrees, 50 cm and 10 degrees. A query without a pose is a miss.

RAW AND CORRECTED ROTATION
The ground truth orientation has a small constant offset. We estimate it once from the map
images, never from the queries. Results are always stored without (raw) and with this
correction (corrected). State in the report which one a table shows.

MAIN FUNCTIONS
  gt_pose                        true pose of the frame or event camera at a time
  make_result_row                one line of results.csv: pose, errors and passed limits
  results_frame, save_results, load_results   build, write and read the results table
  summarize                      recall and median errors of a table
  estimate_rotation_correction   finds the constant offset, ignoring outliers
  check_gt_frame_convention      warns if the ground truth seems to be used incorrectly

DETAILS
Pose evaluation, results schema and metrics, identical for frames, E2VID and EI-Nexus.

Conventions
  * poses of the localizer: cam_from_world (R_cw, t_cw) in the metric, GT-aligned map frame;
  * ground truth: camera-to-world of the FRAME camera at t_ref (never at the window end);
  * for event queries the estimated pose is the EVENT camera's, so the ground truth is converted first:
        T_wc_event = T_wc_frame @ T_frame_from_event      (calibration extrinsic, ~1.6 deg / ~4.5 mm);
  * failed localizations count as misses in recall; medians are reported over successes
    (`*_success`) and with failures counted as +inf (`*_all`);
  * optional constant ROTATION CORRECTION R_corr of the frame-camera ground truth (R_gt' = R_gt @ R_corr),
    estimated once from the map frames (see estimate_rotation_correction). Raw metrics are always kept;
    corrected rotation errors / recalls go to extra `*_corr` columns.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

from .data import Calibration, GroundTruth

DEFAULT_THRESHOLDS = ((0.10, 3.0), (0.25, 5.0), (0.50, 10.0))   # (metres, degrees)


def thr_name(t_thr: float, r_thr: float) -> str:
    """Same naming as the WP1 notebook: 0.10m_3deg."""
    return f'{t_thr:.2f}m_{int(r_thr)}deg'


def pass_col(t_thr: float, r_thr: float) -> str:
    return 'pass_' + thr_name(t_thr, r_thr)


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle (deg) of the relative rotation R_a^T R_b."""
    c = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def gt_pose(gt: GroundTruth, calib: Calibration, t_s: float, camera: str = 'frame', R_corr: np.ndarray | None = None):
    """Ground-truth pose of `camera` ('frame' | 'event') at t_s as (center (3,), R_wc (3,3), quat_xyzw (4,)).

    R_corr (3x3, optional) is a constant rotation applied in the frame-camera frame before the extrinsic:
    T_wc_frame' = T_wc_frame @ [R_corr | 0].
    """
    T_wc = gt.T_wc(t_s)
    if R_corr is not None:
        T_wc[:3, :3] = T_wc[:3, :3] @ np.asarray(R_corr)
    T_wc = T_wc @ calib.T_frame_from_camera(camera)
    R = T_wc[:3, :3]
    return T_wc[:3, 3].copy(), R.copy(), Rot.from_matrix(R).as_quat()


def center_and_R_wc(R_cw: np.ndarray, t_cw: np.ndarray):
    """cam_from_world (R_cw, t_cw) -> (camera center in world, R_wc)."""
    R_wc = np.asarray(R_cw).T
    return -R_wc @ np.asarray(t_cw).reshape(3), R_wc


def pose_errors(R_cw: np.ndarray, t_cw: np.ndarray, gt_center: np.ndarray, gt_R_wc: np.ndarray) -> dict:
    c, R_wc = center_and_R_wc(R_cw, t_cw)
    return {'err_t_m': float(np.linalg.norm(c - gt_center)),
            'err_r_deg': rotation_angle_deg(gt_R_wc, R_wc),
            'est_center': c, 'est_R_wc': R_wc}


# --------------------------------------------------------------------------------------
# Results schema
# --------------------------------------------------------------------------------------

META_DEFAULTS = {            # method-specific fields; leave NaN / '' where not applicable
    'run_id': '',            # free label of the configuration (e.g. 'e2vid_N30000_K10_center')
    'representation': '',    # e.g. 'e2vid', 'voxel16', ...
    'window_anchor': '',     # 'center' | 'end'
    'window_mode': '',       # 'count' | 'time' | ''
    'window_value': np.nan,  # N events or ms
    'warmup_k': np.nan,      # requested K
    'warmup_used': np.nan,   # K actually available
    'window_start_s': np.nan,
    'window_end_s': np.nan,
    'n_events': np.nan,
}


def result_columns(thresholds: Sequence = DEFAULT_THRESHOLDS) -> list:
    return (['method', 'camera', 'query_name', 'frame_id', 't_frame_s', 'exposure_ms', 't_ref_s', 'gt_time_s']
            + list(META_DEFAULTS)
            + ['status', 'success', 'num_inliers', 'num_matches_2d3d', 'inlier_ratio',
               'gt_tx', 'gt_ty', 'gt_tz', 'gt_qx', 'gt_qy', 'gt_qz', 'gt_qw',
               'est_tx', 'est_ty', 'est_tz', 'est_qx', 'est_qy', 'est_qz', 'est_qw',
               'err_t_m', 'err_r_deg']
            + [pass_col(*t) for t in thresholds]
            + ['err_r_deg_corr'] + [pass_col(*t) + '_corr' for t in thresholds]
            + ['runtime_s'])


def make_result_row(query: Mapping, *, method: str, camera: str, gt: GroundTruth, calib: Calibration,
                    est: Mapping | None = None, status: str | None = None, meta: Mapping | None = None,
                    thresholds: Sequence = DEFAULT_THRESHOLDS, runtime_s: float = np.nan,
                    R_corr: np.ndarray | None = None) -> dict:
    """One row of results_*.csv.

    query : mapping with name, frame_id, t_frame_s, exposure_ms, t_ref_s (a row of queries.csv)
    est   : None if localization failed, else dict with R_cw (3x3), t_cw (3,) and optionally
            num_inliers, num_matches_2d3d.
    R_corr: constant rotation correction of the ground truth (3x3) -> fills err_r_deg_corr and pass_*_corr.
    status: 'ok' by default when est is given, 'pnp_failed' when not; pass e.g. 'skipped_few_events'
            when no localization was attempted.
    """
    t_ref = float(query['t_ref_s'])
    gt_c, gt_R, gt_q = gt_pose(gt, calib, t_ref, camera)

    row = {c: np.nan for c in result_columns(thresholds)}
    row.update({
        'method': method, 'camera': camera,
        'query_name': query['name'], 'frame_id': str(query.get('frame_id', '')),
        't_frame_s': float(query.get('t_frame_s', np.nan)), 'exposure_ms': float(query.get('exposure_ms', np.nan)),
        't_ref_s': t_ref, 'gt_time_s': t_ref,
        'gt_tx': gt_c[0], 'gt_ty': gt_c[1], 'gt_tz': gt_c[2],
        'gt_qx': gt_q[0], 'gt_qy': gt_q[1], 'gt_qz': gt_q[2], 'gt_qw': gt_q[3],
        'runtime_s': runtime_s,
    })
    row.update(META_DEFAULTS)
    if meta:
        unknown = set(meta) - set(META_DEFAULTS)
        if unknown:
            raise KeyError(f'Unknown meta fields {sorted(unknown)}; allowed: {sorted(META_DEFAULTS)}')
        row.update(meta)

    ok = est is not None
    row['success'] = bool(ok)
    row['status'] = status if status is not None else ('ok' if ok else 'pnp_failed')
    row['num_inliers'] = int(est.get('num_inliers', 0)) if ok else 0
    row['num_matches_2d3d'] = int(est.get('num_matches_2d3d', 0)) if ok else 0
    row['inlier_ratio'] = (row['num_inliers'] / max(row['num_matches_2d3d'], 1)) if ok else 0.0
    if ok:
        e = pose_errors(np.asarray(est['R_cw']), np.asarray(est['t_cw']), gt_c, gt_R)
        q = Rot.from_matrix(e['est_R_wc']).as_quat()
        row.update(est_tx=e['est_center'][0], est_ty=e['est_center'][1], est_tz=e['est_center'][2],
                   est_qx=q[0], est_qy=q[1], est_qz=q[2], est_qw=q[3],
                   err_t_m=e['err_t_m'], err_r_deg=e['err_r_deg'])
        if R_corr is not None:
            _, gt_R_corr, _ = gt_pose(gt, calib, t_ref, camera, R_corr)
            row['err_r_deg_corr'] = rotation_angle_deg(gt_R_corr, e['est_R_wc'])
    for t_thr, r_thr in thresholds:
        row[pass_col(t_thr, r_thr)] = bool(ok and row['err_t_m'] <= t_thr and row['err_r_deg'] <= r_thr)
        if R_corr is not None:
            row[pass_col(t_thr, r_thr) + '_corr'] = bool(ok and row['err_t_m'] <= t_thr and row['err_r_deg_corr'] <= r_thr)
    return row


def results_frame(rows: Sequence[Mapping], thresholds: Sequence = DEFAULT_THRESHOLDS) -> pd.DataFrame:
    cols = result_columns(thresholds)
    df = pd.DataFrame(list(rows))
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols + [c for c in df.columns if c not in cols]]


def save_results(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_results(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={'frame_id': str, 'query_name': str})


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def _summ(g: pd.DataFrame, thresholds, rcol: str = 'err_r_deg') -> dict:
    n = len(g)
    ok = g['success'].astype(bool)
    et, er = g['err_t_m'].where(ok, np.inf), g[rcol].where(ok, np.inf)
    out = {
        'n_queries': n,
        'n_success': int(ok.sum()),
        'success_rate': float(ok.mean()) if n else np.nan,
        'median_err_t_m_success': float(g.loc[ok, 'err_t_m'].median()) if ok.any() else np.nan,
        'median_err_r_deg_success': float(g.loc[ok, rcol].median()) if ok.any() else np.nan,
        'median_err_t_m_all': float(et.median()) if n else np.nan,
        'median_err_r_deg_all': float(er.median()) if n else np.nan,
    }
    for t_thr, r_thr in thresholds:
        out['recall_' + thr_name(t_thr, r_thr)] = float(((g['err_t_m'] <= t_thr) & (g[rcol] <= r_thr) & ok).mean()) * 100 if n else np.nan
    return out


def summarize(df: pd.DataFrame, thresholds: Sequence = DEFAULT_THRESHOLDS, by: Sequence | str | None = None,
              corrected: bool = False) -> pd.DataFrame:
    """Metrics per group (`by`, e.g. ['method', 'window_value']) or for the whole table.

    recall_* are percentages over ALL queries (failures are misses). `*_success` medians use
    successful queries only, `*_all` medians count failures as +inf.
    corrected=True uses err_r_deg_corr (constant-rotation-corrected ground truth) instead of err_r_deg.
    """
    rcol = 'err_r_deg_corr' if corrected else 'err_r_deg'
    if by is None:
        return pd.DataFrame([_summ(df, thresholds, rcol)])
    by = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, g in df.groupby(by, dropna=False, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **_summ(g, thresholds, rcol)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Constant rotation correction of the ground truth (estimated on the MAP frames)
# --------------------------------------------------------------------------------------


def estimate_rotation_correction(R_gt_wc, R_est_wc, n_sigma: float = 3.0, min_scale_deg: float = 0.5,
                                 max_iter: int = 20) -> dict:
    """Constant R_corr with R_gt' = R_gt @ R_corr minimising the rotation residual to R_est.

    R_gt_wc, R_est_wc : (N,3,3) camera-to-world rotations of the same cameras (GT frame camera vs. SfM map).
    Robust: the chordal mean is re-estimated after discarding residuals above
    max(n_sigma * 1.4826 * MAD, min_scale_deg) until the inlier set stops changing.
    """
    R_gt_wc, R_est_wc = np.asarray(R_gt_wc), np.asarray(R_est_wc)
    rel = Rot.from_matrix(np.einsum('nji,njk->nik', R_gt_wc, R_est_wc))      # R_gt^T R_est
    keep = np.ones(len(rel), dtype=bool)
    mean = rel.mean()
    for _ in range(max_iter):
        res = np.degrees((mean.inv() * rel).magnitude())
        scale = 1.4826 * np.median(res[keep])
        new_keep = res <= max(n_sigma * scale, min_scale_deg)
        if new_keep.sum() < 3 or (new_keep == keep).all():
            break
        keep = new_keep
        mean = rel[keep].mean()
    res = np.degrees((mean.inv() * rel).magnitude())
    raw = np.degrees(rel.magnitude())
    return {'R_corr': mean.as_matrix(), 'angle_deg': float(np.degrees(mean.magnitude())),
            'axis': (mean.as_rotvec() / max(mean.magnitude(), 1e-12)).tolist(),
            'n_total': int(len(rel)), 'n_used': int(keep.sum()),
            'median_raw_err_deg': float(np.median(raw)), 'median_residual_deg': float(np.median(res[keep])),
            'p90_residual_deg': float(np.percentile(res[keep], 90))}


def rotation_correction_from_map_poses(map_R_cw: Mapping[str, np.ndarray], frames: pd.DataFrame, gt: GroundTruth,
                                       **kw) -> dict:
    """Estimate R_corr from the SfM map frames. map_R_cw: image name -> R_cam_from_world in the GT-aligned map
    (e.g. from pycolmap: im.cam_from_world().rotation.matrix()). GT is taken at each frame's t_ref."""
    t_ref = frames.set_index('filename')['t_ref_s']
    names = [n for n in map_R_cw if n in t_ref.index and gt.contains(t_ref[n])]
    R_gt = np.stack([gt.T_wc(t_ref[n])[:3, :3] for n in names])
    R_est = np.stack([np.asarray(map_R_cw[n]).T for n in names])
    out = estimate_rotation_correction(R_gt, R_est, **kw)
    out['source'] = 'map frames'
    out['n_names'] = len(names)
    return out


def save_rotation_correction(info: Mapping, path) -> None:
    d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=2))


def load_rotation_correction(path) -> np.ndarray:
    return np.asarray(json.loads(Path(path).read_text())['R_corr'], dtype=np.float64)


def add_corrected_columns(df: pd.DataFrame, R_corr: np.ndarray, calib: Calibration,
                          thresholds: Sequence = DEFAULT_THRESHOLDS) -> pd.DataFrame:
    """Add err_r_deg_corr and pass_*_corr to an existing results table (e.g. the WP1 results_frames.csv).

    Uses gt_q* / est_q* in the table. Rows with camera == 'event' have the extrinsic already applied to their GT,
    so the correction is conjugated: R_corr_event = R_fe^T R_corr R_fe (same angle, different axis).
    If there is no `camera` column, all rows are treated as frame-camera rows.
    """
    df = df.copy()
    cams = df['camera'] if 'camera' in df.columns else pd.Series('frame', index=df.index)
    R_fe = calib.T_frame_from_event[:3, :3]
    corr = {'frame': np.asarray(R_corr), 'event': R_fe.T @ np.asarray(R_corr) @ R_fe}
    errs = np.full(len(df), np.nan)
    for i, (idx, r) in enumerate(df.iterrows()):
        if not bool(r['success']):
            continue
        Rg = Rot.from_quat([r['gt_qx'], r['gt_qy'], r['gt_qz'], r['gt_qw']]).as_matrix() @ corr[cams[idx]]
        Re = Rot.from_quat([r['est_qx'], r['est_qy'], r['est_qz'], r['est_qw']]).as_matrix()
        errs[i] = rotation_angle_deg(Rg, Re)
    df['err_r_deg_corr'] = errs
    ok = df['success'].astype(bool)
    for t_thr, r_thr in thresholds:
        df[pass_col(t_thr, r_thr) + '_corr'] = ok & (df['err_t_m'] <= t_thr) & (df['err_r_deg_corr'] <= r_thr)
    return df


# --------------------------------------------------------------------------------------
# Diagnostic: is the ground truth really the frame camera?
# --------------------------------------------------------------------------------------


def check_gt_frame_convention(df: pd.DataFrame, max_err_t_m: float = 0.25, max_err_r_deg: float = 10.0) -> dict:
    """Run on the results of the FRAME baseline (camera == 'frame').

    If the ground truth were a different rigid body than the frame camera (or the hand-eye calibration were
    slightly off), the localization errors would contain a constant rotation/translation offset. Reports, over
    successful queries with errors below (max_err_t_m, max_err_r_deg) so that gross PnP failures do not corrupt
    the mean:
      offset_rot_deg / offset_trans_mm   : size of the mean relative pose  (R_gt^T R_est, R_gt^T (c_est - c_gt))
      offset_rot_axis_gt_cam             : its rotation axis in the ground-truth camera frame
      scatter_rot_deg / scatter_trans_mm : median deviation around that mean
    A systematic offset is suspected when it is clearly larger than its scatter.
    """
    ok = df['success'].astype(bool) & (df['camera'] == 'frame')
    g = df[ok & (df['err_t_m'] <= max_err_t_m) & (df['err_r_deg'] <= max_err_r_deg)]
    info = {'n_used': int(len(g)), 'n_excluded_outliers': int(ok.sum() - len(g))}
    if len(g) < 3:
        return {**info, 'verdict': 'too few successful frame queries'}
    R_gt = Rot.from_quat(g[['gt_qx', 'gt_qy', 'gt_qz', 'gt_qw']].to_numpy())
    R_est = Rot.from_quat(g[['est_qx', 'est_qy', 'est_qz', 'est_qw']].to_numpy())
    rel = R_gt.inv() * R_est
    mean = rel.mean()
    off_rot = float(np.degrees(mean.magnitude()))
    axis = (mean.as_rotvec() / max(mean.magnitude(), 1e-12)).tolist()
    scat_rot = float(np.median(np.degrees((mean.inv() * rel).magnitude())))
    d = R_gt.inv().apply(g[['est_tx', 'est_ty', 'est_tz']].to_numpy() - g[['gt_tx', 'gt_ty', 'gt_tz']].to_numpy())
    mean_d = d.mean(axis=0)
    off_t = float(np.linalg.norm(mean_d) * 1000)
    scat_t = float(np.median(np.linalg.norm(d - mean_d, axis=1)) * 1000)
    suspicious = (off_rot > max(0.5, 2 * scat_rot)) or (off_t > max(5.0, 2 * scat_t))
    return {**info, 'offset_rot_deg': off_rot, 'offset_rot_axis_gt_cam': axis, 'scatter_rot_deg': scat_rot,
            'offset_trans_mm': off_t, 'scatter_trans_mm': scat_t,
            'offset_trans_in_gt_cam_frame_mm': (mean_d * 1000).tolist(),
            'verdict': 'possible systematic offset: check the GT body / hand-eye calibration' if suspicious
            else 'no systematic offset: consistent with GT = frame camera'}
