"""Read one EDS scene: images, ground truth, calibration and events.

WHAT IT PROVIDES
  load_frames        table of all camera images with their times
  GroundTruth        true camera path; gives the pose at any time by interpolation
  Camera             size, focal length and lens distortion of one camera
  Calibration        both cameras (frame and event) and how they are mounted to each other
  EventStore         reads parts of events.h5 without loading the whole file, which can be
                     several GB. A small time index makes searching by time fast.
  copy_events_local  checked copy of events.h5 in the local cache folder
  load_scene         loads all of the above for the scene in the settings
Every other step reads the dataset through this file, so times and coordinate systems are
handled in one place.

EDS data access: config, frame timestamps, ground truth, calibration and events.

Conventions (taken from the WP1 / E2VID notebooks):
  * all times are seconds (float64) unless a name ends in `_raw`;
  * ground-truth poses are camera-to-world (T_wc) of the FRAME camera, quaternions are (x, y, z, w);
  * `t_ref_s` of a frame = exposure midpoint = t_frame_s + 0.5 * exposure_ms * 1e-3;
  * calibration JSON is the one written by the E2VID notebook: cameras 'frame' and 'event'
    (COLMAP OPENCV order fx, fy, cx, cy, k1, k2, p1, p2) and T_frame_from_event with
    X_frame = T_frame_from_event @ X_event.

WORDS USED HERE
  t_ref_s   time in seconds at which we want to know the camera pose
  raw       time as stored in the events file (whole ticks, microseconds in EDS)
"""
from __future__ import annotations

import copy
import json
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

try:  # registers extra HDF5 compression filters if events.h5 needs them
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------


def legacy_view(cfg):
    """Internal adapter for the preserved data reader conventions."""
    paths = cfg['paths']
    return {'abs': {k: Path(v) for k,v in paths['files'].items()},
            'paths': {'calib_json': Path(paths['calibration'])},
            'split': cfg['experiment']['split'], 'events': cfg['scene']['events']}


# --------------------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------------------

FRAME_COLUMNS = ['frame_id', 't_frame_s', 'exposure_ms', 'gain_db', 'filename']


def load_frames(cfg: dict, check_files: bool = True) -> pd.DataFrame:
    """Frame table sorted by time with columns FRAME_COLUMNS + t_ref_s.

    Frames whose PNG is missing on disk are dropped (with a warning) when check_files=True.
    If the optional integer-microsecond file exists, it is compared with the main file;
    the result is stored in df.attrs['timestamp_check'].
    """
    p = cfg['abs']['frame_timestamps']
    df = pd.read_csv(p, sep=r'\s+', comment='#', header=None, names=FRAME_COLUMNS,
                     dtype={'frame_id': str, 'filename': str})
    df = df.sort_values('t_frame_s').reset_index(drop=True)
    if not (np.diff(df['t_frame_s'].to_numpy()) > 0).all():
        raise ValueError(f'Frame timestamps in {p} are not strictly increasing')

    if cfg['split'].get('use_exposure_midpoint', True):
        df['t_ref_s'] = df['t_frame_s'] + 0.5 * df['exposure_ms'] * 1e-3
    else:
        df['t_ref_s'] = df['t_frame_s']

    check = {'file': None, 'n_checked': 0, 'max_abs_diff_us': None, 'ok': None}
    p2 = cfg['abs'].get('frame_timestamps_check')
    if p2 is not None and Path(p2).exists():
        us = np.loadtxt(p2, dtype=np.int64, comments='#')
        check['file'] = str(p2)
        if len(us) == len(df):
            diff = np.abs(df['t_frame_s'].to_numpy() * 1e6 - us.astype(np.float64))
            check.update(n_checked=len(us), max_abs_diff_us=float(diff.max()), ok=bool(diff.max() <= 2.0))
        else:
            check.update(n_checked=0, ok=False)
        if not check['ok']:
            warnings.warn(f'{p} and {p2} disagree (see df.attrs["timestamp_check"]): {check}')
    df.attrs['timestamp_check'] = check

    if check_files:
        img_dir = Path(cfg['abs']['images_dir'])
        on_disk = {q.name for q in img_dir.iterdir() if q.suffix.lower() in ('.png', '.jpg', '.jpeg')}
        missing = ~df['filename'].isin(on_disk)
        if missing.any():
            warnings.warn(f'{int(missing.sum())} frames listed in timestamps have no image on disk; dropped')
            df = df[~missing].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------


class GroundTruth:
    """Time-interpolated ground-truth trajectory (camera-to-world of the frame camera)."""

    def __init__(self, t: np.ndarray, pos: np.ndarray, quat_xyzw: np.ndarray):
        t = np.asarray(t, dtype=np.float64)
        if not (np.diff(t) > 0).all():
            raise ValueError('Ground-truth timestamps must be strictly increasing')
        self.t, self.pos, self.quat = t, np.asarray(pos, float), np.asarray(quat_xyzw, float)
        self._slerp = Slerp(self.t, Rot.from_quat(self.quat))

    @classmethod
    def from_file(cls, path) -> 'GroundTruth':
        arr = np.loadtxt(path, comments='#')            # t px py pz qx qy qz qw
        if arr.ndim != 2 or arr.shape[1] != 8:
            raise ValueError(f'{path}: expected 8 columns (t px py pz qx qy qz qw), got {arr.shape}')
        return cls(arr[:, 0], arr[:, 1:4], arr[:, 4:8])

    @property
    def t0(self) -> float:
        return float(self.t[0])

    @property
    def t1(self) -> float:
        return float(self.t[-1])

    def contains(self, t_s) -> np.ndarray:
        t_s = np.asarray(t_s, dtype=np.float64)
        return (t_s >= self.t0) & (t_s <= self.t1)

    def at(self, t_s):
        """(position, quaternion xyzw) at t_s. Scalar in -> (3,), (4,); array in -> (N,3), (N,4)."""
        t = np.asarray(t_s, dtype=np.float64)
        scalar = t.ndim == 0
        t = np.atleast_1d(t)
        if not self.contains(t).all():
            bad = t[~self.contains(t)]
            raise ValueError(f'{len(bad)} time(s) outside ground truth [{self.t0:.6f}, {self.t1:.6f}], e.g. {bad[0]:.6f}')
        pos = np.stack([np.interp(t, self.t, self.pos[:, i]) for i in range(3)], axis=-1)
        quat = self._slerp(t).as_quat()
        return (pos[0], quat[0]) if scalar else (pos, quat)

    def T_wc(self, t_s: float) -> np.ndarray:
        """4x4 camera-to-world pose of the frame camera at t_s."""
        pos, quat = self.at(float(t_s))
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat(quat).as_matrix()
        T[:3, 3] = pos
        return T


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------


@dataclass
class Camera:
    role: str                       # 'frame' | 'event'
    model: str                      # COLMAP model name, 'OPENCV'
    width: int
    height: int
    params: np.ndarray              # fx, fy, cx, cy, k1, k2, p1, p2

    @property
    def K(self) -> np.ndarray:
        fx, fy, cx, cy = self.params[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        """OpenCV distortion vector (k1, k2, p1, p2)."""
        return np.asarray(self.params[4:8], dtype=np.float64)


@dataclass
class Calibration:
    cameras: dict
    T_event_from_frame: np.ndarray  # X_event = T @ X_frame
    T_frame_from_event: np.ndarray  # X_frame = T @ X_event
    source: str = ''

    @classmethod
    def from_json(cls, path) -> 'Calibration':
        d = json.loads(Path(path).read_text())
        cams = {role: Camera(role, c.get('colmap_model', 'OPENCV'), int(c['width']), int(c['height']),
                             np.asarray(c['params'], dtype=np.float64))
                for role, c in d['cameras'].items()}
        T_ef = np.asarray(d['T_event_from_frame'], dtype=np.float64)
        T_fe = np.asarray(d['T_frame_from_event'], dtype=np.float64)
        if not np.allclose(T_ef @ T_fe, np.eye(4), atol=1e-8):
            raise ValueError('T_event_from_frame and T_frame_from_event are not inverses of each other')
        return cls(cams, T_ef, T_fe, d.get('source', str(path)))

    def camera(self, role: str) -> Camera:
        return self.cameras[role]

    def T_frame_from_camera(self, role: str) -> np.ndarray:
        """Pose of camera `role` expressed in the frame-camera frame (identity for the frame camera)."""
        if role == 'frame':
            return np.eye(4)
        if role == 'event':
            return self.T_frame_from_event
        raise KeyError(role)

    @property
    def extrinsic_rotation_deg(self) -> float:
        c = (np.trace(self.T_frame_from_event[:3, :3]) - 1) / 2
        return float(np.degrees(np.arccos(np.clip(c, -1, 1))))

    @property
    def extrinsic_translation_mm(self) -> float:
        return float(np.linalg.norm(self.T_frame_from_event[:3, 3]) * 1000)


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------

UNIT_SCALE = {'s': 1, 'ms': 10**3, 'us': 10**6, 'ns': 10**9}   # ticks per second


def copy_events_local(src: Path, dst: Path, expected_sha=None) -> Path:
    """Content-verified local copy; interrupted copies never become visible."""
    from .config import sha256_file
    import os, uuid
    src, dst = Path(src), Path(dst)
    expected_sha = expected_sha or sha256_file(src)
    if dst.exists() and sha256_file(dst) == expected_sha:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.partial-' + uuid.uuid4().hex)
    try:
        shutil.copyfile(src, tmp)
        if sha256_file(tmp) != expected_sha:
            raise ValueError('Event copy checksum mismatch')
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


class EventStore:
    """Random access to events.h5 (datasets t, x, y, p) with a cached coarse time index.

    Index arithmetic is done in raw integer ticks; the public API uses seconds.
    """

    def __init__(self, path, first_frame_t_s: float | None = None, time_unit: str | None = None,
                 time_offset_s: float = 0.0, index_step: int = 65536, index_cache_dir=None):
        self.path = Path(path)
        self.f = h5py.File(self.path, 'r')
        missing = [k for k in 'txyp' if k not in self.f]
        if missing:
            raise KeyError(f'Datasets {missing} not in {self.path}; top-level keys: {list(self.f.keys())}')
        self.t, self.x, self.y, self.p = (self.f[k] for k in 'txyp')
        self.n = len(self.t)
        if self.n == 0: raise ValueError("Empty event stream")
        if not (len(self.x) == len(self.y) == len(self.p) == self.n):
            raise ValueError('t, x, y, p have different lengths')
        self.time_offset_s = float(time_offset_s)
        self.index_step = int(index_step)

        try:
            self.t0_raw, self.t1_raw = self.t[0].item(), self.t[-1].item()
        except OSError as e:
            raise RuntimeError('Cannot read events (compression filter?): pip install hdf5plugin, restart, retry') from e

        # ---- time unit
        if time_unit is None:
            if first_frame_t_s is None:
                raise ValueError('Give time_unit or first_frame_t_s so the event time unit can be detected')
            diffs = {u: abs(self.t0_raw / s + self.time_offset_s - first_frame_t_s) for u, s in UNIT_SCALE.items()}
            time_unit = min(diffs, key=diffs.get)
            if diffs[time_unit] > 3600:
                raise ValueError(f'Event clock does not match frame clock (first event {self.t0_raw}, '
                                 f'first frame {first_frame_t_s:.3f} s). Set events.time_unit / time_offset_s.')
        if time_unit == 's' and self.t.dtype.kind in 'iu':
            raise ValueError('Integer event timestamps cannot be in seconds')
        self.unit = time_unit
        self.scale = UNIT_SCALE[time_unit]

        # ---- coarse time index (cached on disk)
        self.time_index = self._load_or_build_index(index_cache_dir)
        if not np.all(np.diff(self.time_index) >= 0):
            raise ValueError('Event timestamps are not sorted')

    # ---- unit helpers
    def raw_to_s(self, raw):
        return np.asarray(raw) / self.scale + self.time_offset_s

    def s_to_raw(self, s) -> int:
        return int(round((float(s) - self.time_offset_s) * self.scale)) if self.t.dtype.kind in "iu" else (float(s) - self.time_offset_s) * self.scale

    @property
    def t0_s(self) -> float:
        return float(self.raw_to_s(self.t0_raw))

    @property
    def t1_s(self) -> float:
        return float(self.raw_to_s(self.t1_raw))

    @property
    def mean_rate_ev_per_s(self) -> float:
        return self.n / max(self.t1_s - self.t0_s, 1e-9)

    # ---- index
    def _load_or_build_index(self, cache_dir):
        step = self.index_step
        cache = None
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            cache = Path(cache_dir) / f'time_index_{self.path.stat().st_size}_{self.n}_{step}.npy'
            if cache.exists():
                idx = np.load(cache)
                if len(idx) == -(-self.n // step):
                    return idx
        block = step * 256   # multiple of step: every block starts on an index entry
        parts = [np.asarray(self.t[s0:min(s0 + block, self.n)])[::step] for s0 in range(0, self.n, block)]
        idx = np.concatenate(parts)
        if cache is not None:
            import os, uuid
            tmp = cache.with_name(cache.name + ".partial-" + uuid.uuid4().hex)
            with tmp.open("wb") as f: np.save(f, idx)
            os.replace(tmp, cache)
        return idx

    def _search_raw(self, value_raw: int, side: str) -> int:
        j = int(np.searchsorted(self.time_index, value_raw, side=side))
        lo = max((j - 1) * self.index_step, 0)
        hi = min(j * self.index_step, self.n - 1)
        block = self.t[lo:hi + 1]
        return lo + int(np.searchsorted(block, value_raw, side=side))

    def index_at_time(self, t_s: float, side: str = 'right') -> int:
        """First event index with t > t_s (side='right') or t >= t_s (side='left')."""
        return self._search_raw(self.s_to_raw(t_s), side)

    def time_of_index(self, i: int) -> float:
        return float(self.raw_to_s(self.t[int(i)].item()))

    # ---- reading
    def read(self, a: int, b: int) -> dict:
        """Events [a, b): dict(t_s, x, y, p) with t_s absolute seconds (float64)."""
        a, b = max(int(a), 0), min(int(b), self.n)
        t = np.asarray(self.t[a:b])
        return {'t_s': self.raw_to_s(t).astype(np.float64), 'x': np.asarray(self.x[a:b]),
                'y': np.asarray(self.y[a:b]), 'p': np.asarray(self.p[a:b])}

    def count_between(self, t_a_s: float, t_b_s: float) -> int:
        return self.index_at_time(t_b_s, 'right') - self.index_at_time(t_a_s, 'right')

    def span_of_n_events_before(self, t_s: float, n: int) -> float:
        """Duration (s) of the n events that precede t_s; nan if there are fewer than n."""
        c = self.index_at_time(t_s, 'right')
        if c - n < 0:
            return float('nan')
        return t_s - self.time_of_index(c - n)

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------------------
# Convenience
# --------------------------------------------------------------------------------------


@dataclass
class Scene:
    cfg: dict
    frames: pd.DataFrame
    gt: GroundTruth
    calib: Calibration
    events: EventStore | None = field(default=None)


def load_scene(cfg: dict, with_events: bool = True, check_files: bool = True) -> Scene:
    from .config import sha256_file
    view = legacy_view(cfg)
    frames = load_frames(view, check_files=check_files)
    gt = GroundTruth.from_file(view['abs']['ground_truth'])
    calib = Calibration.from_json(view['paths']['calib_json'])
    ev = None
    if with_events:
        src = view['abs']['events']
        fingerprint = sha256_file(src)
        cache = Path(cfg['paths']['cache_root']) / fingerprint
        path = copy_events_local(src, cache / 'events.h5', fingerprint)
        ec = view['events']
        ev = EventStore(path, first_frame_t_s=float(frames['t_frame_s'].iloc[0]),
                        time_unit=ec.get('time_unit'), time_offset_s=ec.get('time_offset_s',0),
                        index_step=ec.get('index_step',65536), index_cache_dir=cache)
    return Scene(cfg, frames, gt, calib, ev)
