"""Choose which events belong to a query.

WHY
An event camera has no images, only a stream of single brightness changes. To localize it
at one moment, we first cut a "window" of events around that moment. The size and position
of this window are main settings of the project (experiments E04, E05 and E06).

PARTS
  WindowSpec       describes a window (mode, value, anchor)
  Window           the resulting range of events, with its start, end and status
  window_indices   finds the range for one query, without reading the events
  read_window      reads the events of that range
A window that leaves the recording or has too few events gets a "skipped" status. The query
then counts as not localized; it is not removed from the statistics.

The localization step uses this file for WP3. E2VID also needs warm-up windows, so WP2 has
its own function with the same meaning of the settings: `plan_windows` in e2vid.py.

DETAILS
Event windows around a reference time, shared by the E2VID and EI-Nexus paths.

A window is defined by
    mode   : 'time'  -> value = duration in milliseconds
             'count' -> value = number of events
    anchor : 'center' -> the window is centred on t_ref (the pose of the window = the pose at t_ref). DEFAULT.
             'end'    -> the window ends at t_ref (causal; this is how EI-Nexus / MVSEC windows are built)

For 'count' windows the anchor is applied to the event INDEX (the middle event, or the last event, is the last event
with t <= t_ref); this is also what the E2VID notebook does. For 'time' windows it is applied to time.

Usage:
    w = window_indices(store, t_ref, WindowSpec('time', 33.0, 'center'))
    ev = store.read(w.a, w.b)          # dict(t_s, x, y, p)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import EventStore

MODES = ('time', 'count')
ANCHORS = ('center', 'end')


@dataclass(frozen=True)
class WindowSpec:
    mode: str                 # 'time' (value in ms) | 'count' (value in events)
    value: float
    anchor: str = 'center'    # 'center' | 'end'

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        if self.anchor not in ANCHORS:
            raise ValueError(f'anchor must be one of {ANCHORS}')
        if self.value <= 0:
            raise ValueError('value must be positive')

    @property
    def label(self) -> str:
        v = f'{self.value:g}ms' if self.mode == 'time' else f'{int(self.value)}ev'
        return f'{self.mode}_{v}_{self.anchor}'


@dataclass
class Window:
    a: int                    # first event index (inclusive)
    b: int                    # last event index (exclusive)
    t_start_s: float
    t_end_s: float
    status: str               # 'ok' | 'skipped_out_of_range' | 'skipped_few_events'

    @property
    def n_events(self) -> int:
        return max(self.b - self.a, 0)

    @property
    def duration_ms(self) -> float:
        return (self.t_end_s - self.t_start_s) * 1e3


def window_indices(store: EventStore, t_ref_s: float, spec: WindowSpec, min_events: int = 1000) -> Window:
    """Index range [a, b) of the events of the window; never reads the events themselves."""
    if spec.mode == 'time':
        dt = spec.value * 1e-3
        t0, t1 = (t_ref_s - dt / 2, t_ref_s + dt / 2) if spec.anchor == 'center' else (t_ref_s - dt, t_ref_s)
        if t0 < store.t0_s or t1 > store.t1_s:
            return Window(0, 0, t0, t1, 'skipped_out_of_range')
        a = store.index_at_time(t0, 'right')
        b = store.index_at_time(t1, 'right')
    else:
        n = int(spec.value)
        c = store.index_at_time(t_ref_s, 'right')          # first event with t > t_ref
        a, b = (c - n // 2, c + (n - n // 2)) if spec.anchor == 'center' else (c - n, c)
        if a < 0 or b > store.n:
            return Window(0, 0, float('nan'), float('nan'), 'skipped_out_of_range')
        t0, t1 = store.time_of_index(a), store.time_of_index(b - 1)
    status = 'ok' if (b - a) >= min_events else 'skipped_few_events'
    return Window(int(a), int(b), float(t0), float(t1), status)


def read_window(store: EventStore, w: Window) -> dict:
    """dict(t_s, x, y, p) of the window (empty arrays for skipped windows)."""
    if w.status == 'skipped_out_of_range':
        z = np.zeros(0)
        return {'t_s': z, 'x': z, 'y': z, 'p': z}
    return store.read(w.a, w.b)
