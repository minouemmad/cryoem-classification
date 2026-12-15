import json, os
import numpy as np
R = '/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn'
raw, N = f'{R}/J4001raw/nu_consensus', f'{R}/J4001clean/nu_consensus'
base, ab = json.load(open(f'{raw}/cryosparc_job.json')), json.load(open(f'{raw}/junk_job.json'))['abinit_k4']
P_dir = '/data/hCFTR/mae2183/cs_projects/CS-j4001-rae-window-centre-scan-plateau-sizes'
def key(p, i):
    b = os.path.basename(p.decode())
    return (b.split('_', 1)[1] if '/imported/' in p.decode() else b), int(i)
a = np.load(f'{raw}/J4001raw_particles.cs')
keep = set()
for k in (2, 3):
    c = np.load(f'{P_dir}/{ab}/{ab}_class_{k:02d}_final_particles.cs')
    src = np.load(f'{P_dir}/{ab}/{ab}_final_particles.cs') if 'blob/path' not in c.dtype.names else c
    if src is not c:
        src = src[np.isin(src['uid'], c['uid'])]
    if 'blob/path' in src.dtype.names:
        keep |= {key(p, i) for p, i in zip(src['blob/path'], src['blob/idx'])}
    else:
        imp = np.load(f"{P_dir}/{base['import_particles']}/imported_particles.cs")
        imp = imp[np.isin(imp['uid'], c['uid'])]
        keep |= {key(p, i) for p, i in zip(imp['blob/path'], imp['blob/idx'])}
sub = a[np.array([key(p, i) in keep for p, i in zip(a['blob/path'], a['blob/idx'])])]
assert len(sub) == len(keep), (len(sub), len(keep))
os.makedirs(N, exist_ok=True); os.makedirs(f'{R}/J4001clean/inputs', exist_ok=True)
with open(f'{N}/J4001clean_particles.cs', 'wb') as f:
    np.save(f, sub)
spec = lambda j: {k: v for k, v in api.jobs.find_one('P17', j).model_dump()['spec']['params'].items() if v is not None and k not in ('random_seed', 'random_seed_default', 'compute_use_ssd')}
mk = lambda j, t, ti: api.jobs.create('P17', base['workspace'], spec(j), type=t, title=f'J4001clean: {ti}')
homo = mk(base['homo'], 'homo_refine_new', 'homogeneous refinement (junk classes removed)')
bp = mk(base['backproject'], 'homo_reconstruct', 'backprojection of homo-refine poses')
nu = mk(base['nu'], 'nonuniform_refine_new', 'NU consensus (poses)')
conn = lambda j, slot, out, src: api.jobs.connect('P17', j.uid, slot, source_output_name=out, source_job_uid=src)
conn(homo, 'particles', 'particles_class_2', ab); conn(homo, 'particles', 'particles_class_3', ab); conn(homo, 'volume', 'volume_class_3', ab)
conn(bp, 'particles', 'particles', homo.uid)
conn(nu, 'particles', 'particles', homo.uid); conn(nu, 'volume', 'volume', bp.uid)
d = dict(base, abinit=ab, homo=homo.uid, backproject=bp.uid, nu=nu.uid)
json.dump(d, open(f'{N}/cryosparc_job.json', 'w'), indent=1)
print('J4001clean', len(sub), json.dumps(d))
