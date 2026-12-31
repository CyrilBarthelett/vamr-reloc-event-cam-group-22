"""Make all report figures from the finished runs. Needs the project environment
(README of the project), the dataset and the artifacts folder:
    python make_figures.py <project folder> [window_length robustness representation maps failures]
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]
LIGHT = '01_peanuts_light'
SCENES = [('00_peanuts_dark', 'dark'), (LIGHT, 'light'), ('08_peanuts_running', 'running'),
          ('02_rocket_earth_light', 'rocket light'), ('03_rocket_earth_dark', 'rocket dark')]
WP1, WP2, WP3 = '#1baf7a', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'pdf.fonttype': 42, 'axes.titlesize': 7})


def recall(experiment, thr=0.1):
    """Window setting -> recall in percent at 10 cm / 3 deg, corrected rotation."""
    f = ROOT / 'experiments' / experiment / 'results' / LIGHT / 'metrics_full.csv'
    rows = [r for r in csv.DictReader(open(f)) if r['rotation'] == 'corrected' and float(r['threshold_m']) == thr]
    return zip(*sorted((float(r['experiment'].split(':')[1]), 100 * float(r['recall'])) for r in rows))


def clean(ax):
    ax.grid(axis='y', color='0.9', lw=.5); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)


def window_length():
    style = {'WP2 (E2VID)': (WP2, 'o', '-'), 'WP3 (EI-Nexus)': (WP3, 's', '--')}
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75), sharey=True)
    panels = [('Duration (ms)', {'WP2 (E2VID)': 'E03_wp2_duration', 'WP3 (EI-Nexus)': 'E04_wp3_duration'}, [10, 20, 50, 100], 1),
              ('Events (thousands)', {'WP2 (E2VID)': 'E02_wp2_event_count', 'WP3 (EI-Nexus)': 'E05_wp3_event_count'}, [15, 50, 150, 470], 1000)]
    for ax, (label, series, ticks, unit) in zip(axes, panels):
        for name, exp in series.items():
            x, y = recall(exp); c, m, ls = style[name]
            ax.plot([v / unit for v in x], y, ls, marker=m, color=c, lw=1.4, ms=4, label=name)
        ax.set_xscale('log'); ax.set_xticks(ticks, [str(t) for t in ticks]); ax.minorticks_off()
        ax.set_xlabel(label); ax.set_ylim(0, 100); clean(ax)
    axes[0].set_ylabel('Recall (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .91), pad=.3); fig.savefig(HERE / 'window_length.pdf')


def robustness():
    d = list(csv.DictReader(open(ROOT / 'experiments/summary/robustness.csv')))
    panels = [('turning_deg_s', 'Turning speed (°/s)'), ('speed_m_s', 'Speed (m/s)'),
              ('nearest_map_deg', 'Angle to nearest map image (°)'), ('brightness', 'Mean image brightness')]
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.9), sharey=True)
    for ax, (cond, label) in zip(axes, panels):
        for m, name, c, mk, ls in (('WP1', 'WP1 (frames)', WP1, '^', ':'), ('WP2', 'WP2 (E2VID)', WP2, 'o', '-'), ('WP3-A', 'WP3 (EI-Nexus, A)', WP3, 's', '--'), ('WP3-A + filter', 'WP3, confidence ≥ 0.1', WP3, 'D', '-')):
            r = [x for x in d if x['condition'] == cond and x['method'] == m]
            ax.plot(range(len(r)), [100 * float(x['share_localized']) for x in r], ls, marker=mk, color=c, lw=1.4, ms=4, label=name)
        ax.set_xticks(range(len(r)), [x['bin'].replace('over ', '>') + '\nn=' + x['queries'] for x in r])
        ax.set_xlabel(label); ax.set_ylim(0, 105); ax.set_xlim(-.3, len(r) - .7); clean(ax)
    axes[0].set_ylabel('Recall (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .87), pad=.3, w_pad=1.2); fig.savefig(HERE / 'robustness.pdf', bbox_inches='tight', pad_inches=.02)


def representation(scene='00_peanuts_dark', frame='frame_0000000660.png'):
    """The same query as camera frame, E2VID image and event picture."""
    import cv2
    from reloc import failures as F
    wp2 = F.read_runs(ROOT, scene, 'E01_baseline_generalization')['WP2']; picture = F.read_runs(ROOT, scene, 'E10_representation')['event-picture']
    images = Path(json.loads((wp2 / 'resolved_config.json').read_text())['paths']['files']['images_dir'])
    def made(run):
        token = json.loads((run / 'manifest.json').read_text())['identity']['dependencies']['e2vid']
        return F.by_token(ROOT / 'artifacts' / scene / 'e2vid', token) / 'images' / frame
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.0))
    for ax, p, title in zip(axes, (images / frame, made(wp2), made(picture)), ('Camera frame', 'E2VID image', 'Event picture')):
        ax.imshow(cv2.imread(str(p))[:, :, ::-1]); ax.axis('off'); ax.set_title(title, pad=2)
    fig.subplots_adjust(0, 0, 1, .88, wspace=.03); fig.savefig(HERE / 'representation.pdf', dpi=250)


def open_scene(name, events=False):
    from reloc import failures as F
    from reloc.data import load_scene
    runs = F.read_runs(ROOT, name, 'E01_baseline_generalization'); _, spmap = F.upstream(ROOT, runs['WP1'])
    cfg = json.loads((runs['WP3-A'] / 'resolved_config.json').read_text())
    return runs, spmap, cfg, load_scene(cfg, with_events=events, check_files=False)


def maps():
    """Map from above: 3D points, ground truth path, estimated positions of the map images."""
    import numpy as np, pycolmap
    from reloc import evaluate as ev
    fig, axes = plt.subplots(1, 5, figsize=(6.9, 1.75))
    for ax, (name, short) in zip(axes, SCENES):
        _, spmap, _, S = open_scene(name); rec = pycolmap.Reconstruction(str(spmap / 'sfm')); t = S.frames.set_index('filename').t_ref_s
        pts = np.array([p.xyz for p in rec.points3D.values()])
        est = {i.name: i.projection_center() for i in rec.images.values()}
        gt = {n: ev.gt_pose(S.gt, S.calib, t[n])[0] for n in est}
        first, last = min(est), max(est); ts = np.linspace(t[first], t[last], 600)
        path = np.array([ev.gt_pose(S.gt, S.calib, x)[0] for x in ts])
        ax.scatter(pts[:, 0], pts[:, 1], s=.3, color='0.72', lw=0, rasterized=True, label='3D points')
        ax.plot(path[:, 0], path[:, 1], color='0.15', lw=.8, label='ground truth path')
        bad = [n for n in est if np.linalg.norm(est[n] - gt[n]) > .2]; good = [n for n in est if n not in bad]
        ax.scatter(*np.array([est[n][:2] for n in good]).T, s=7, color=WP2, lw=0, zorder=3, label='map image')
        for k, n in enumerate(bad):
            e, g = est[n], gt[n]; ax.plot([g[0], e[0]], [g[1], e[1]], color='#d03b3b', lw=1, zorder=4)
            ax.scatter(*e[:2], s=22, marker='X', color='#d03b3b', lw=0, zorder=5, label='map image, error > 20 cm' if k == 0 else None)
            ax.annotate(str(int(n[6:-4])), e[:2], xytext={1480: (-22, -2), 1520: (3, -9)}.get(int(n[6:-4]), (4, 3)), textcoords='offset points', fontsize=6, color='#a02020')
        allp = np.vstack([path[:, :2]] + [np.array(list(est.values()))[:, :2]]); lo, hi = allp.min(0), allp.max(0); c = (lo + hi) / 2; h = max((hi - lo).max() * .5 * 1.7, 1.)
        ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h * .8, c[1] + h * .8); ax.set_aspect('equal'); ax.set_title(f'{name[:2]} ({short})')
        ax.set_xlabel('x (m)'); ax.spines[['top', 'right']].set_visible(False)
        if name == LIGHT: handles = ax.get_legend_handles_labels()
    axes[0].set_ylabel('y (m)')
    leg = fig.legend(*handles, loc='upper center', ncol=4, frameon=False); leg.legend_handles[0].set_sizes([10])
    fig.tight_layout(rect=(0, 0, 1, .93), pad=.4); fig.savefig(HERE / 'maps.pdf', dpi=300, bbox_inches='tight', pad_inches=.02)


# scene, frame, method, cause
CASES = [(LIGHT, 1740, 'WP1', 'misplaced map image'), (LIGHT, 1740, 'WP2', 'same query, localized'),
         ('02_rocket_earth_light', 2100, 'WP1', 'motion blur'), ('02_rocket_earth_light', 2100, 'WP2', 'same query, localized'),
         (LIGHT, 1540, 'WP2', 'missing and misplaced map images'), (LIGHT, 1780, 'WP3-A', 'wrong matches'),
         ('00_peanuts_dark', 620, 'WP3-A', 'dim scene, wrong matches'), ('08_peanuts_running', 1060, 'WP3-A', 'empty floor, wrong matches')]


def failures():
    """Query with its matches to the map image that holds most of the inliers."""
    import cv2, numpy as np, pandas as pd, pycolmap
    from reloc import failures as F
    from reloc.einexus import EventUndistorter, render_events
    fig, axes = plt.subplots(4, 2, figsize=(6.9, 6.05)); cache = {}
    for k, (ax, (name, frame, m, cause)) in enumerate(zip(axes.flat, CASES)):
        if name not in cache:
            runs, spmap, cfg, S = open_scene(name, True); cache[name] = runs, cfg, S, pycolmap.Reconstruction(str(spmap / 'sfm'))
        runs, cfg, S, rec = cache[name]; run = runs[m]; images = Path(cfg['paths']['files']['images_dir'])
        q = pd.read_csv(run / 'results.csv').set_index('frame_id').loc[frame]
        z = np.load(run / 'corr' / (Path(q.query_name).stem + '.npz')); ok = z['inlier_mask'].astype(bool); ids = z['points3D_ids']; kp = z['keypoints_px']
        obs = {i.name: {p.point3D_id: p.xy for p in i.points2D if p.has_point3D()} for i in rec.images.values()}
        ref = max(obs, key=lambda n: sum(j in obs[n] for j in ids[ok]))
        if m == 'WP1': im = cv2.imread(str(images / q.query_name))
        elif m == 'WP2':
            dep = json.loads((run / 'manifest.json').read_text())['identity']['dependencies']['e2vid']; e2 = F.by_token(ROOT / 'artifacts' / name / 'e2vid', dep)
            im = cv2.imread(str(e2 / pd.read_csv(e2 / 'reconstruction_manifest.csv').set_index('query_name').png[q.query_name]))
        else:
            cam = S.calib.camera('event'); x, y, p = F.undistorted_events(S, EventUndistorter(cam), cam, q.t_ref_s); im = render_events(x, y, p, cam.width, cam.height)
        rim = cv2.imread(str(images / ref)); h, w = im.shape[:2]; rh, rw = rim.shape[:2]; s = h / rh; rim = cv2.resize(rim, (round(rw * s), h)); gap = 10
        both = np.full((h, w + gap + rim.shape[1], 3), 255, np.uint8); both[:, :w] = im; both[:, w + gap:] = rim
        ax.imshow(both[:, :, ::-1]); ax.axis('off'); rng = np.random.default_rng(0); shown = {}
        for good, color, lw in ((False, '#e34948', .35), (True, '#3ddc84', .5)):
            idx = [i for i in np.flatnonzero(ok == good) if ids[i] in obs[ref]]; shown[good] = len(idx)
            for i in rng.permutation(idx)[:50]:
                a = kp[i]; b = np.asarray(obs[ref][ids[i]]) * s + [w + gap, 0]; ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, alpha=.8)
        ax.set_xlim(0, both.shape[1]); ax.set_ylim(h, 0)
        ax.set_title(f'({"abcdefgh"[k]}) {dict(SCENES)[name]} {frame}, {m[:3]}: {100 * q.err_t_m:.0f} cm, {q.err_r_deg_corr:.0f}°. {cause}', loc='left', pad=2)
        print(name, frame, m, 'ref', ref, 'inliers', int(ok.sum()), 'of', len(ok), 'shown pool', shown)
    fig.tight_layout(pad=.3, h_pad=.6); fig.savefig(HERE / 'failures.pdf', dpi=220)
    for _, _, S, _ in cache.values(): S.events.close()


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'src'))
    for f in (window_length, robustness, representation, maps, failures):
        if not sys.argv[2:] or f.__name__ in sys.argv[2:]: f()
