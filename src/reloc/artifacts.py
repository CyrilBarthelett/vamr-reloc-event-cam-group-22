"""Save the output of every pipeline step so it can be trusted and reused.

THE IDEA
An "artifact" is a folder with the output of one step:
  artifacts/<scene>/<step>/<fingerprint>/
The fingerprint is computed from everything that influences the output: settings, input
files, code, library versions and the earlier steps it builds on. If one of them changes,
the output goes to a new folder. Old results are never overwritten.

MAIN PARTS
  DEPS            which earlier steps each step needs
  identity        collects everything that influences a step. Only settings relevant to
                  that step are included, so changing RANSAC does not rebuild the map.
  digest          turns such a description into the fingerprint
  ArtifactStore   path      folder that belongs to a description
                  verify    checks that an artifact is complete and unchanged
                  begin     creates a temporary folder to write into
                  complete  writes manifest.json and gives the folder its final name

A step that crashes leaves only a hidden ".partial-" folder, never a half-finished result.

IMPORTANT
  * Do not edit files inside an artifact or its manifest.json: it would become invalid.
  * Paths in the manifest use the separator of the system that wrote them. Use Linux
    (Ubuntu/WSL on Windows) for the pipeline, so all artifacts stay compatible.
  * Do not run the same step with the same settings twice at the same time.
"""
import json, hashlib, os, uuid
from pathlib import Path
from .config import safe_name, inside, sha256_file

DEPS={'split':(), 'disk_map':('split',), 'superpoint_map':('disk_map',), 'e2vid':('split',), 'frames_sp':('split','superpoint_map'), 'e2vid_sp':('split','superpoint_map','e2vid'), 'einexus':('split','superpoint_map'), 'frames_disk':('split','disk_map'), 'e2vid_disk':('split','disk_map','e2vid')}
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def identity(cfg, stage, *, inputs, implementation, runtime, dependencies=None):
    """Caller supplies actual input content fingerprints, code and runtime provenance.
    Dependency values must be verified upstream artifact tokens (manifest digests).
    """
    deps=dependencies or {}; e=cfg['experiment']; p=cfg['project']; s=cfg['scene']
    if stage not in DEPS or set(deps)!=set(DEPS[stage]): raise ValueError('Incorrect stage dependencies')
    if not inputs or not implementation or not runtime: raise ValueError('Actual input, implementation and runtime provenance required')
    for v in deps.values():
        if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v): raise ValueError('Invalid dependency token')
    params={}
    if stage=='split': params={'split':e['split'],'events':s['events'],'files':s['files'],'ground_truth_convention':s['ground_truth_convention']}
    elif stage=='disk_map': params=e['disk_mapping']
    elif stage=='superpoint_map': params={'mapping':e['superpoint_mapping'],'models':{k:p['models'][k] for k in ('einexus','superpoint')},'commits':{k:p['software'][k] for k in ('einexus_commit','lightglue_commit')}}
    elif stage=='e2vid': params={'settings':e['e2vid'],'events':s['events'],'model':p['models']['e2vid']}
    else:
        loc={k:v for k,v in e['localization'].items() if k!='query_mode'}
        params={'localization':loc,'evaluation':e['evaluation']}
        if stage=='einexus': params.update(window=e['einexus']['windows'][e['einexus']['window']],events=s['events'])
    payload={'schema':1,'stage':stage,'scene':s['scene'],'calibration_sha256':cfg['calibration_sha256'],'parameters':params,'inputs':inputs,'implementation':implementation,'runtime':runtime,'dependencies':deps}
    return payload

class ArtifactStore:
    def __init__(self,root): self.root=Path(root).resolve()
    def path(self,spec): return inside(self.root,Path(safe_name(spec['scene']))/safe_name(spec['stage'])/digest(spec))
    def verify(self,spec,required):
        path=self.path(spec)
        try:
            m=json.loads((path/'manifest.json').read_text())
            if m['status']!='complete' or digest(m['identity'])!=digest(spec): return None
            if not required or not set(required)<=set(m['outputs']): return None
            for name,h in m['outputs'].items():
                f=inside(path,name)
                if not f.is_file() or sha256_file(f)!=h: return None
            return digest(m)
        except (OSError,ValueError,KeyError,TypeError): return None
    def begin(self,spec):
        path=self.path(spec); path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists(): raise FileExistsError(f'Artifact exists; verify or explicitly quarantine: {path}')
        tmp=path.parent/f'.{path.name}.partial-{uuid.uuid4().hex}'; tmp.mkdir()
        return tmp
    def complete(self,spec,tmp,required,*,resolved_config):
        path=self.path(spec); tmp=Path(tmp).resolve()
        if tmp.parent!=path.parent or not tmp.name.startswith(f'.{path.name}.partial-'): raise ValueError('Invalid staging directory')
        if not required or 'manifest.json' in required: raise ValueError('Required output inventory needed')
        for name in required:
            if not inside(tmp,name).is_file(): raise FileNotFoundError(name)
        if path.exists(): raise FileExistsError(path)
        if (tmp/'manifest.json').exists(): raise ValueError('Reserved manifest already exists')
        (tmp/'resolved_config.json').write_text(json.dumps(resolved_config,indent=2,allow_nan=False))
        outputs={}
        for f in sorted(tmp.rglob('*')):
            if f.is_symlink(): raise ValueError('Symlink not permitted')
            if f.is_file(): outputs[str(f.relative_to(tmp))]=sha256_file(f)
        m={'status':'complete','identity':spec,'outputs':outputs}
        (tmp/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False))
        # Atomic rename on local filesystems; Drive semantics must be validated in Colab.
        os.rename(tmp,path)
        return path
