"""Look at the queries that fail: under which conditions, and what the images look like.

FUNCTIONS
  query_conditions   for every query: camera speed and turning speed, how well the map covers
                     the view, image brightness and contrast, number of events
  analyze_failures   joins the conditions with the errors of finished runs, and makes the
                     table and the two figures
  confidence_test    computes the WP3 poses again from the saved matches, without the matches
                     below a confidence limit (needs no GPU)
  limit_totals       adds up the tables of confidence_test over several scenes
  map_error_effect   median position error before and after subtracting the error of the map
                     images next to each query
  match_statistics   how many matches each query has, and how many agree with its pose

A query FAILS when its error is above 25 cm or 5 degrees (rotation corrected).
Conditions use the ground truth. They only explain results and never enter a pose.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .artifacts import digest
from .config import sha256_file
from . import evaluate as ev, superpoint_localize as sl

FAIL_M,FAIL_DEG=.25,5.
FILTERED='E08_wp3_confidence'   # its runs are WP3 only; WP1 and WP2 are taken from E01 for comparison
SPEED_DT_S=.01      # speeds are measured from 10 ms before to 10 ms after the query
EVENT_MS=33         # event window used for the event count and the event pictures

def read_runs(root,scene,experiment):
    """{method: folder} from the runs_full.csv written by the experiment."""
    root=Path(root); f=root/'experiments'/experiment/'results'/scene/'runs_full.csv'; d=pd.read_csv(f)
    out={}
    for label,p in zip(d.label,d.full):
        p=Path(p); out[label.split(':',1)[1]]=root/'artifacts'/scene/p.parent.name/p.name
    return out

def by_token(folder,token):
    """Upstream artifact with exactly this manifest token."""
    for p in Path(folder).glob('[!.]*'):
        f=p/'manifest.json'
        if f.is_file() and digest(json.loads(f.read_text()))==token: return p
    raise FileNotFoundError(f'No artifact {token[:12]} in {folder}')

def upstream(root,run):
    """Split and SuperPoint map folders of a run."""
    base=run.parent.parent; deps=json.loads((run/'manifest.json').read_text())['identity']['dependencies']
    return by_token(base/'split',deps['split']),by_token(base/'superpoint_map',deps['superpoint_map'])

def event_window(scene,t,ms=EVENT_MS):
    from .events import WindowSpec,window_indices,read_window
    return read_window(scene.events,window_indices(scene.events,t,WindowSpec('time',ms,'center')))

def undistorted_events(scene,und,cam,t):
    e=event_window(scene,t); x,y=und(np.asarray(e['x']),np.asarray(e['y']))
    k=(x>=0)&(x<cam.width)&(y>=0)&(y<cam.height)
    return x[k],y[k],np.asarray(e['p'])[k]

def query_conditions(scene,split,spmap,images_dir):
    import cv2,pycolmap
    gt,cal=scene.gt,scene.calib; times=scene.frames.set_index('filename').t_ref_s; cam=cal.camera('event')
    # Only images that are really in the map: some selected images could not be registered.
    refs=[(n,*ev.gt_pose(gt,cal,times[n])[:2]) for n in pd.read_csv(spmap/'reference_stats.csv').name]
    points=np.array([p.xyz for p in pycolmap.Reconstruction(str(spmap/'sfm')).points3D.values()]); rows=[]
    for q in pd.read_csv(split/'queries.csv',comment='#').itertuples():
        t=q.t_ref_s; c,R,_=ev.gt_pose(gt,cal,t); c0,R0,_=ev.gt_pose(gt,cal,t-SPEED_DT_S); c1,R1,_=ev.gt_pose(gt,cal,t+SPEED_DT_S)
        # Nearest map image: 10 cm count as much as 10 degrees.
        cm,deg,name=min(((100*np.linalg.norm(c-mc),ev.rotation_angle_deg(R,mR),n) for n,mc,mR in refs),key=lambda d:d[0]+d[1])
        ce,Re,_=ev.gt_pose(gt,cal,t,'event'); Y=(points-ce)@Re; Y=Y[Y[:,2]>.05]; uv=Y@cam.K.T; uv=uv[:,:2]/uv[:,2:]
        seen=(uv>=0).all(1)&(uv[:,0]<cam.width)&(uv[:,1]<cam.height)
        gray=cv2.imread(str(Path(images_dir)/q.name),cv2.IMREAD_GRAYSCALE)
        rows.append(dict(query_name=q.name,speed_m_s=np.linalg.norm(c1-c0)/(2*SPEED_DT_S),turning_deg_s=ev.rotation_angle_deg(R0,R1)/(2*SPEED_DT_S),
            map_points_in_view=int(seen.sum()),median_depth_m=float(np.median(Y[seen,2])) if seen.any() else np.nan,nearest_map=name,nearest_map_cm=cm,nearest_map_deg=deg,
            brightness=gray.mean(),contrast=gray.std(),events_33ms=len(event_window(scene,t)['x'])))
    return pd.DataFrame(rows)

def analyze_failures(root,scene_name,experiment='E01_baseline_generalization',max_examples=6):
    import cv2
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .data import load_scene
    from .einexus import EventUndistorter,render_events
    root=Path(root).resolve(); runs=read_runs(root,scene_name,experiment); wp3='WP3-A'; before=None
    if experiment==FILTERED:
        base=read_runs(root,scene_name,'E01_baseline_generalization'); runs={**{m:base[m] for m in ('WP1','WP2') if m in base},**runs}; wp3='WP3-A + filter'; before=base.get('WP3-A')
    out=root/'experiments'/experiment/'results'/scene_name/'failures'; out.mkdir(parents=True,exist_ok=True)
    first=next(iter(runs.values())); split,spmap=upstream(root,first); cfg=json.loads((runs.get('WP3-A',first)/'resolved_config.json').read_text())
    images=Path(cfg['paths']['files']['images_dir']); scene=load_scene(cfg,with_events=True,check_files=False)
    try:
        d=query_conditions(scene,split,spmap,images).set_index('query_name'); fails=pd.DataFrame(index=d.index); short={}
        for m,p in runs.items():
            r=pd.read_csv(p/'results.csv').set_index('query_name').loc[d.index]
            d[m+'_cm']=100*r.err_t_m; d[m+'_deg']=r.err_r_deg_corr; d[m+'_inliers']=r.num_inliers
            fails[m]=~(r.success.astype(bool)&(r.err_t_m<=FAIL_M)&(r.err_r_deg_corr<=FAIL_DEG)); d[m+'_fails']=fails[m]
            short[m]=['no pose' if not np.isfinite(a) else f'{100*a:.0f} cm, {b:.0f}°' for a,b in zip(r.err_t_m,r.err_r_deg_corr)]
        fixed=broken=pd.Series(False,index=d.index)
        if before is not None:      # E08: what the filter changed, against the same window in E01
            if upstream(root,before)!=(split,spmap): raise ValueError('E01 and E08 use a different split or map')
            r=pd.read_csv(before/'results.csv').set_index('query_name').loc[d.index]; old=~(r.success.astype(bool)&(r.err_t_m<=FAIL_M)&(r.err_r_deg_corr<=FAIL_DEG))
            old_short=['no pose' if not np.isfinite(a) else f'{100*a:.0f} cm, {b:.0f}°' for a,b in zip(r.err_t_m,r.err_r_deg_corr)]
            fixed=old&~fails['WP3-A']; broken=~old&fails['WP3-A']; d['WP3-A_fails_without_filter']=old
        d.round(4).to_csv(out/'conditions.csv')
        def save(fig,name):
            for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=170)
            plt.close(fig)
        # Figure 1: turning speed against map coverage, one panel per method.
        show=[m for m in ('WP1','WP2','WP3-A') if m in runs]; fig,axs=plt.subplots(1,len(show),figsize=(3.4*len(show),3.1),sharex=True,sharey=True,squeeze=False)
        for ax,m in zip(axs[0],show):
            f=fails[m]
            ax.scatter(d.turning_deg_s[~f],d.nearest_map_deg[~f],s=34,facecolor='none',edgecolor='#2a78d6',lw=1.4,label='localized')
            ax.scatter(d.turning_deg_s[f],d.nearest_map_deg[f],s=52,marker='X',color='#d03b3b',edgecolor='white',lw=.7,label='failed')
            if before is not None and m=='WP3-A': ax.scatter(d.turning_deg_s[fixed],d.nearest_map_deg[fixed],s=42,marker='D',color='#1f9d55',edgecolor='white',lw=.7,label='fixed by the filter')
            ax.set_title(f'{wp3 if m=="WP3-A" else m}: {f.sum()} of {len(f)} fail'+(f'\n({fixed.sum()} fixed, {broken.sum()} newly failing)' if before is not None and m=='WP3-A' else ''),fontsize=10,loc='left'); ax.set_xlabel('Turning speed (°/s)'); ax.grid(color='#e4e4e0',lw=.6); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False)
        axs[0,0].set_ylabel('Angle to nearest map image (°)'); h,l=axs[0,-1].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.08)); fig.tight_layout(); save(fig,'conditions')
        # Figure 2: examples, first the queries on which most methods fail.
        order=fails.sum(axis=1).sort_values(ascending=False,kind='stable'); pick=sorted(order[order>0].index[:max_examples])
        if before is not None:      # the failures left with the filter, then up to two that it fixed
            left=order[fails['WP3-A'].loc[order.index]].index; good=order[fixed.loc[order.index]].index[:2]; pick=sorted(left[:max_examples-len(good)])+sorted(good)
        if pick:
            cam=scene.calib.camera('event'); und=EventUndistorter(cam); times=scene.frames.set_index('filename').t_ref_s; e2=None
            if 'WP2' in runs:
                e2=by_token(root/'artifacts'/scene_name/'e2vid',json.loads((runs['WP2']/'manifest.json').read_text())['identity']['dependencies']['e2vid']); png=pd.read_csv(e2/'reconstruction_manifest.csv').set_index('query_name').png
            heads=['Camera image (WP1)','Reconstructed (WP2)',f'Events, {EVENT_MS} ms ({wp3}'+(')' if before is None else '; was = without)'),'Nearest map image']; fig,axs=plt.subplots(len(pick),4,figsize=(12,2.55*len(pick)),squeeze=False)
            for row,n in zip(axs,pick):
                x,y,p=undistorted_events(scene,und,cam,times[n]); i=d.index.get_loc(n); c=d.loc[n]
                pics=[cv2.imread(str(images/n)),cv2.imread(str(e2/png[n])) if e2 is not None else None,render_events(x,y,p,cam.width,cam.height),cv2.imread(str(images/c.nearest_map))]
                notes=[f'{int(Path(n).stem.split("_")[1])}: '+(short['WP1'][i] if 'WP1' in runs else ''),short['WP2'][i] if 'WP2' in runs else '',(short['WP3-A'][i] if 'WP3-A' in runs else '')+('' if before is None else f' (was {old_short[i]})'),f'{c.nearest_map_cm:.0f} cm, {c.nearest_map_deg:.0f}° away; turning {c.turning_deg_s:.0f}°/s']
                if before is not None: notes[2]=('Fixed: ' if fixed[n] else 'Newly failing: ' if broken[n] else 'Still fails: ')+notes[2]
                for ax,im,note in zip(row,pics,notes):
                    ax.axis('off'); ax.set_title(note,fontsize=9,loc='left')
                    if im is not None: ax.imshow(im[:,:,::-1])
            for ax,t in zip(axs[0],heads): ax.set_title(t+'\n'+ax.get_title(loc='left'),fontsize=9,loc='left')
            fig.tight_layout(); save(fig,'examples')
        return out
    finally: scene.events.close()

CHUNKS=12   # queries are split in parts, so all processes stay busy

def _poses(job):
    method,run,calibration,limits,seeds,part=job; from .data import Calibration
    from scipy.spatial.transform import Rotation
    cal=Calibration.from_json(calibration); r=pd.read_csv(run/'results.csv').iloc[part::CHUNKS]; cam=cal.camera('event'); rows=[]
    for q in r.itertuples():
        z=np.load(run/'corr'/(Path(q.query_name).stem+'.npz')); keys=np.c_[z['query_indices'],z['points3D_ids']]
        for limit in limits:
            k=z['confidence']>=limit
            for seed in seeds:
                est,_,status=sl.solve_pose(z['keypoints_px'][k],z['points3D_xyz'][k],keys[k],cam,12.,seed) if k.sum()>3 else (None,None,'no_2d3d_matches')
                row=dict(method=method,query_name=q.query_name,limit=limit,seed=seed,status=status,n_matches=int(k.sum()),err_t_m=np.nan)
                if est:
                    c,R=ev.center_and_R_wc(est['R_cw'],est['t_cw']); row.update(num_inliers=est['num_inliers'],err_t_m=np.linalg.norm(c-[q.gt_tx,q.gt_ty,q.gt_tz]),est_R=R)
                rows.append(row)
    return rows

def confidence_test(root,scene_name,experiment='E01_baseline_generalization',limits=(0.,.1,.2),seeds=(0,1,2),workers=6):
    """Limit 0 with seed 0 must give exactly the stored results; this is checked."""
    from .data import Calibration
    from scipy.spatial.transform import Rotation
    root=Path(root).resolve(); runs={m:p for m,p in read_runs(root,scene_name,experiment).items() if p.parent.name=='einexus'}; jobs=[]; gt={}; stored={}
    for m,p in runs.items():
        cfg=json.loads((p/'resolved_config.json').read_text()); want=json.loads((p/'manifest.json').read_text())['identity']; cpath=next(f for f in (root/cfg['scene']['calibration'],root/'config'/cfg['scene']['calibration'],root/cfg['project']['dataset_root']/cfg['scene']['calibration']) if f.is_file()); cal=Calibration.from_json(cpath)
        rot=next(f for f in (root/'artifacts'/scene_name/'disk_map').glob('*/rotation_correction.json') if sha256_file(f)==want['inputs']['rotation_correction']); F=cal.T_frame_from_event[:3,:3]; C=F.T@ev.load_rotation_correction(rot)@F
        for q in pd.read_csv(p/'results.csv').itertuples():
            gt[m,q.query_name]=Rotation.from_quat([q.gt_qx,q.gt_qy,q.gt_qz,q.gt_qw]).as_matrix()@C; stored[m,q.query_name]=q.err_t_m
        jobs.extend((m,p,cpath,(limit,),tuple(seeds),part) for limit in limits for part in range(CHUNKS))
    with ProcessPoolExecutor(workers) as pool: d=pd.DataFrame([r for rows in pool.map(_poses,jobs) for r in rows])
    d['err_r_deg_corr']=[ev.rotation_angle_deg(gt[r.method,r.query_name],r.est_R) if isinstance(r.est_R,np.ndarray) else np.nan for r in d.itertuples()]
    if 0. in limits and 0 in seeds:
        base=d[(d.limit==0)&(d.seed==0)]
        if not np.allclose(base.err_t_m,[stored[k] for k in zip(base.method,base.query_name)],atol=1e-6,equal_nan=True): raise ValueError('Stored results not reproduced')
    for t,a in ((.1,3),(.25,5),(.5,10)): d[f'{100*t:.0f}cm_{a}deg']=(d.err_t_m<=t)&(d.err_r_deg_corr<=a)
    cols=[c for c in d if c.endswith('deg') and 'cm_' in c]; g=d.groupby(['method','limit','seed'])[cols].sum().reset_index()
    out=root/'experiments'/experiment/'results'/scene_name/'failures'; out.mkdir(parents=True,exist_ok=True); g.to_csv(out/'confidence_limit.csv',index=False); return g

def limit_totals(tables):
    """Queries localized with each limit: summed over the scenes, averaged over the seeds.
    `tables` is {scene: table of confidence_test}. Method "all" is the sum of the WP3 variants."""
    d=pd.concat([t.assign(scene=s) for s,t in tables.items()]); cols=[c for c in d if c.endswith('deg') and 'cm_' in c]
    tested=d.groupby('scene').apply(lambda g: frozenset(zip(g.limit,g.seed)),include_groups=False)
    if tested.nunique()!=1: raise ValueError('The scenes were tested with different limits or seeds')
    def mean(g,keys): return g.groupby(keys+['limit','seed'])[cols].sum().groupby(level=keys+['limit']).mean().round(2).reset_index()
    return pd.concat([mean(d.assign(method='all'),['method']),mean(d,['method'])],ignore_index=True)

def subtract_map_error(errors,offsets,half):
    """(error, error minus the mean offset of the neighbors) for every query, as lengths.
    `errors` is {frame: error vector of the query}, `offsets` {frame: error vector of the map
    image}. The neighbors are the map images `half` frames before and after the query. A query
    without any neighbor in the map is left out; with one neighbor, only that one counts."""
    rows=[]
    for f,e in errors.items():
        near=[offsets[k] for k in (f-half,f+half) if k in offsets]
        if near: rows.append((np.linalg.norm(e),np.linalg.norm(e-np.mean(near,0))))
    return np.array(rows).reshape(-1,2)

def map_error_effect(root,scene_name,experiment='E01_baseline_generalization'):
    """One row per method. Uses the ground truth, so it only explains the errors."""
    import pycolmap
    from .data import load_scene
    root=Path(root).resolve(); runs=read_runs(root,scene_name,experiment); rows=[]; number=lambda name: int(Path(name).stem.split('_')[1])
    cfg=json.loads((runs['WP1']/'resolved_config.json').read_text()); half=cfg['experiment']['split']['map_step']//2
    scene=load_scene(cfg,with_events=False,check_files=False); times=scene.frames.set_index('filename').t_ref_s; _,spmap=upstream(root,runs['WP1'])
    offsets={number(i.name):i.projection_center()-ev.gt_pose(scene.gt,scene.calib,times[i.name])[0] for i in pycolmap.Reconstruction(str(spmap/'sfm')).images.values()}
    for m,p in runs.items():
        if upstream(root,p)[1]!=spmap: raise ValueError(f'{m} uses a different map')
        r=pd.read_csv(p/'results.csv'); n=len(r); r=r[r.success.astype(bool)]
        e=r[['est_tx','est_ty','est_tz']].to_numpy(float)-r[['gt_tx','gt_ty','gt_tz']].to_numpy(float)
        d=100*subtract_map_error(dict(zip(map(number,r.query_name),e)),offsets,half); a,b=np.median(d,axis=0) if len(d) else (np.nan,np.nan)
        rows.append(dict(scene=scene_name,method=m,queries=n,queries_used=len(d),median_error_cm=round(a,2),median_without_map_error_cm=round(b,2)))
    return pd.DataFrame(rows)

def match_shares(inlier,confidence,limit):
    """Of one query: number of matches, share that agrees with the pose, share below the
    confidence limit, and share of those that agrees with the pose (shares from 0 to 1)."""
    inlier=np.asarray(inlier,bool); low=np.asarray(confidence)<limit; mean=lambda x: x.mean() if len(x) else np.nan
    return len(inlier),mean(inlier),mean(low),mean(inlier[low])

def match_statistics(root,scene_name,experiment='E01_baseline_generalization',limit=.1):
    """One row per method: medians over the queries. A match counts as correct if it is an
    inlier of the ESTIMATED pose. When that pose is wrong, its inliers are wrong as well."""
    rows=[]
    for m,p in read_runs(root,scene_name,experiment).items():
        d=[]
        for f in sorted((p/'corr').glob('*.npz')):
            with np.load(f) as z: d.append(match_shares(z['inlier_mask'],z['confidence'],limit))
        if not d: raise FileNotFoundError(f'No saved matches in {p}')
        n,i,low,il=pd.DataFrame(d).median()     # leaves out queries without a value
        rows.append(dict(scene=scene_name,method=m,queries=len(d),matches=int(round(n)),inliers_percent=round(100*i,1),below_limit_percent=round(100*low,1),inliers_below_limit_percent=round(100*il,1) if np.isfinite(il) else np.nan))
    return pd.DataFrame(rows)
