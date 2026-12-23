"""Divide the images of a scene into map images and queries.

WHY
The map is built from some images and tested on others. The two groups must never overlap,
otherwise the test would be too easy. All methods get exactly the same queries, so their
results can be compared.

FUNCTIONS
  make_split     applies the rules below and returns a SplitResult
  save_split     writes queries.csv, map_frames.txt, dropped_queries.csv and split.json
  read_queries   reads queries.csv (its first line is a comment and must be skipped)
prepare.py calls this file as part of the first pipeline step.

Map / query split. One query set for ALL methods (frames, E2VID, EI-Nexus).

Rules
  * map frames: every `map_step`-th frame (by index), kept only if t_ref lies inside the ground truth;
  * query frames: disjoint from the map, chosen by `query_selection`:
        time_midpoint  the non-map frame whose t_ref is closest to the time midpoint of two consecutive map frames
        index_midpoint WP1-notebook behaviour: frame index map_step//2 + k*map_step
        all_non_map    every non-map frame
  * a query is DROPPED for every method if
        - its t_ref is outside the ground-truth span,
        - fewer than `min_history_s` of events precede t_ref (E2VID warm-up, EI-Nexus dt),
        - fewer than `min_future_s` of events follow t_ref (needed by window_anchor = center).
    So K, N_events, window length etc. can be varied up to the configured limits without changing the queries.

With the baseline (map_step 40) every 40th image goes into the map, and the image halfway
between two map images becomes a query.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import GroundTruth

QUERY_COLUMNS = ['name', 'frame_id', 't_frame_s', 'exposure_ms', 't_ref_s']   # same as the WP1 queries.txt
DROP_REASONS = ('outside_gt', 'insufficient_event_history', 'insufficient_event_future')


@dataclass
class SplitResult:
    frames: pd.DataFrame      # all frames + in_gt_range, role in {map, query, dropped_query, unused}
    map_df: pd.DataFrame      # QUERY_COLUMNS (+ frame_index) of the map frames
    queries_df: pd.DataFrame  # QUERY_COLUMNS (+ frame_index) of the kept queries
    dropped_df: pd.DataFrame  # candidate queries that were dropped, with `reason`
    params: dict

    def summary(self) -> dict:
        reasons = self.dropped_df['reason'].value_counts().to_dict() if len(self.dropped_df) else {}
        return {
            'n_frames': int(len(self.frames)),
            'n_map': int(len(self.map_df)),
            'n_queries': int(len(self.queries_df)),
            'n_dropped_queries': int(len(self.dropped_df)),
            'dropped_by_reason': {r: int(reasons.get(r, 0)) for r in DROP_REASONS},
            'frames_outside_gt': int((~self.frames['in_gt_range']).sum()),
            **{k: v for k, v in self.params.items()},
        }


def _rows(df: pd.DataFrame, idx) -> pd.DataFrame:
    out = df.iloc[list(idx)][['filename', 'frame_id', 't_frame_s', 'exposure_ms', 't_ref_s']].copy()
    out.insert(0, 'frame_index', list(idx))
    return out.rename(columns={'filename': 'name'}).reset_index(drop=True)


def make_split(frames: pd.DataFrame, gt: GroundTruth, split_cfg: dict, event_range: tuple | None = None) -> SplitResult:
    """Build the split. `event_range` = (first event time, last event time) in seconds, or None to skip event checks."""
    df = frames.reset_index(drop=True).copy()
    t_ref = df['t_ref_s'].to_numpy()
    df['in_gt_range'] = gt.contains(t_ref)
    in_gt = df['in_gt_range'].to_numpy()

    step = int(split_cfg['map_step'])
    mode = split_cfg.get('query_selection', 'time_midpoint')
    min_hist = float(split_cfg.get('min_history_s', 0.0))
    min_fut = float(split_cfg.get('min_future_s', 0.0))

    # ---- map frames
    map_idx = [i for i in range(0, len(df), step) if in_gt[i]]
    map_set = set(map_idx)
    if len(map_idx) < 3:
        raise ValueError('Fewer than 3 map frames inside the ground-truth span')

    # ---- candidate queries
    if mode == 'time_midpoint':
        cand = []
        for a, b in zip(map_idx[:-1], map_idx[1:]):
            between = [i for i in range(a + 1, b) if i not in map_set]
            if not between:
                continue
            target = 0.5 * (t_ref[a] + t_ref[b])
            cand.append(min(between, key=lambda i: abs(t_ref[i] - target)))
    elif mode == 'index_midpoint':
        cand = [i for i in range(step // 2, len(df), step) if i not in map_set]
    elif mode == 'all_non_map':
        cand = [i for i in range(len(df)) if i not in map_set]
    else:
        raise ValueError(f"Unknown query_selection {mode!r}")

    # ---- filters shared by all methods
    if event_range is None and (min_hist > 0 or min_fut > 0):
        warnings.warn('make_split: no event_range given, event-history/future checks are skipped')
    kept, dropped = [], []
    for i in cand:
        reason = None
        if not in_gt[i]:
            reason = 'outside_gt'
        elif event_range is not None and t_ref[i] - min_hist < event_range[0]:
            reason = 'insufficient_event_history'
        elif event_range is not None and t_ref[i] + min_fut > event_range[1]:
            reason = 'insufficient_event_future'
        (dropped if reason else kept).append((i, reason))

    queries_df = _rows(df, [i for i, _ in kept])
    dropped_df = _rows(df, [i for i, _ in dropped])
    dropped_df['reason'] = [r for _, r in dropped]
    map_df = _rows(df, map_idx)

    if len(queries_df) < 1:
        raise ValueError('No query frames left after filtering')
    assert not (set(map_df['name']) & set(queries_df['name'])), 'Map and query sets overlap'

    df['role'] = 'unused'
    df.loc[map_idx, 'role'] = 'map'
    df.loc[[i for i, _ in dropped], 'role'] = 'dropped_query'
    df.loc[[i for i, _ in kept], 'role'] = 'query'

    params = dict(map_step=step, query_selection=mode, min_history_s=min_hist, min_future_s=min_fut,
                  use_exposure_midpoint=bool(split_cfg.get('use_exposure_midpoint', True)))
    return SplitResult(df, map_df, queries_df, dropped_df, params)


# ---------------------------------------------------------------------------- I/O


def write_queries(df: pd.DataFrame, path, header: str = '') -> None:
    """CSV with the WP1 columns (name, frame_id, t_frame_s, exposure_ms, t_ref_s) and a '#' header line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in QUERY_COLUMNS if c in df.columns]
    path.write_text((f'# {header}\n' if header else '') + df[cols].to_csv(index=False, float_format='%.6f'))


def read_queries(path) -> pd.DataFrame:
    return pd.read_csv(path, comment='#', dtype={'frame_id': str, 'name': str})


def save_split(split: SplitResult, out_dir) -> dict:
    """Write queries.csv, map_frames.txt, dropped_queries.csv and split.json into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hdr = f"shared query set | {json.dumps(split.params)}"
    write_queries(split.queries_df, out / 'queries.csv', hdr)
    (out / 'map_frames.txt').write_text(f'# {len(split.map_df)} map frames\n' + '\n'.join(split.map_df['name']) + '\n')
    split.dropped_df.to_csv(out / 'dropped_queries.csv', index=False, float_format='%.6f')
    (out / 'split.json').write_text(json.dumps(split.summary(), indent=2))
    return {'queries': out / 'queries.csv', 'map_frames': out / 'map_frames.txt',
            'dropped': out / 'dropped_queries.csv', 'summary': out / 'split.json'}
