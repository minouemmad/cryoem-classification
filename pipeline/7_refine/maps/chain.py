# Class-map refinement for any dataset, exec'd in `cryosparcm cli` (env.sh: cs).  Globals: api, D ($MAPS/<DS><TAG>/), SETS, RECON (bool, default True: consensus-pose
# reconstruction), CLSNU (bool: own-pose NU per class from the consensus NU map, params NUPC), LOCAL (bool), NUP (consensus NU param overrides),
# PROJ / WS / HOST / GPU / NU_TEMPLATE (cryoSPARC project, workspace, lane host, GPU, NU job whose parameters are copied; defaults P17 / W1 / hudson / 2 / J452)
#   import all particles + consensus seed -> NU refine (consensus poses on this stack);  per class: import class STAR -> Particle Sets intersect with the NU particles
#   (keeps consensus poses) -> homogeneous reconstruction (+ optional local refinement).  State: D/cs/state.json
import json, os
g = globals(); sd = json.load(open(D + 'seeds/seeds.json')); meta = sd['_meta']; DS = meta['ds']; os.makedirs(D + 'cs', exist_ok=True); STATE = D + 'cs/state.json'
st = json.load(open(STATE)) if os.path.exists(STATE) else {}; save = lambda: json.dump(st, open(STATE, 'w'), indent=1); P, W = g.get('PROJ', 'P17'), g.get('WS', 'W1'); HOST, GPU = g.get('HOST', 'hudson'), int(g.get('GPU', 2)); new = []
P_nu = dict({k: v for k, v in api.jobs.find_one(P, g.get('NU_TEMPLATE', 'J452')).model_dump()['spec']['params'].items() if v is not None and not k.startswith('random_seed')}, **g.get('NUP', {}))
IMP = {'particle_blob_path': '/', 'sign': -1, 'enable_validation': True, 'blob_exists': True, 'ctf_exists': True, 'location_exists': False, 'alignments3D_exists': False}
tag = DS + ' ' + os.path.basename(D.rstrip('/'))
if 'imp_all' not in st:
    j = api.jobs.create(P, W, dict(IMP, particle_meta_path=sd['all']['star']), type='import_particles', title=f'{tag} route B: all particles'); api.jobs.enqueue(P, j.uid, hostname=HOST); st['imp_all'] = j.uid; save()
if 'vol_all' not in st:
    j = api.jobs.create(P, W, {'volume_blob_path': sd['all']['vol'], 'volume_psize': meta['psize']}, type='import_volumes', title=f'{tag} route B: consensus seed'); api.jobs.enqueue(P, j.uid, hostname=HOST); st['vol_all'] = j.uid; save()
if 'nu_all' not in st:
    j = api.jobs.create(P, W, P_nu, type='nonuniform_refine_new', title=f'{tag} route B: consensus NU')
    api.jobs.connect(P, j.uid, 'particles', source_output_name='imported_particles', source_job_uid=st['imp_all']); api.jobs.connect(P, j.uid, 'volume', source_output_name='imported_volume_1', source_job_uid=st['vol_all'])
    api.jobs.enqueue(P, j.uid, hostname=HOST, gpus=[GPU]); st['nu_all'] = j.uid; save(); new.append('nu_all')
NU = st['nu_all']
for s in g.get('SETS', []):
    for k, f in enumerate(sd[s]['stars']):
        if sd[s]['n'][k] < 500: continue
        key = f'{s}_g{k}'
        if 'imp_' + key not in st:
            j = api.jobs.create(P, W, dict(IMP, particle_meta_path=f), type='import_particles', title=f'{tag} route B: {key}'); api.jobs.enqueue(P, j.uid, hostname=HOST); st['imp_' + key] = j.uid; save()
        if 'set_' + key not in st:
            j = api.jobs.create(P, W, {'set_operation': 'intersect', 'set_intersection_field': 'path', 'remove_leading_uid': True}, type='particle_sets', title=f'{tag} route B: {key} (consensus poses)')
            api.jobs.connect(P, j.uid, 'particles_A', source_output_name='particles', source_job_uid=NU); api.jobs.connect(P, j.uid, 'particles_B', source_output_name='imported_particles', source_job_uid=st['imp_' + key])
            api.jobs.enqueue(P, j.uid, hostname=HOST); st['set_' + key] = j.uid; save()
        if g.get('RECON', True) and 'recon_' + key not in st:
            j = api.jobs.create(P, W, {}, type='homo_reconstruct', title=f'{tag} route B: reconstruction {key}')
            api.jobs.connect(P, j.uid, 'particles', source_output_name='intersect', source_job_uid=st['set_' + key]); api.jobs.connect(P, j.uid, 'mask', source_output_name='mask', source_job_uid=NU)
            api.jobs.enqueue(P, j.uid, hostname=HOST, gpus=[GPU]); st['recon_' + key] = j.uid; save(); new.append('recon_' + key)
        if g.get('CLSNU') and 'nu_' + key not in st:
            j = api.jobs.create(P, W, dict(P_nu, **g.get('NUPC', {})), type='nonuniform_refine_new', title=f'{tag} full-res: own-pose NU {key}')
            api.jobs.connect(P, j.uid, 'particles', source_output_name='intersect', source_job_uid=st['set_' + key]); api.jobs.connect(P, j.uid, 'volume', source_output_name='volume', source_job_uid=NU)
            api.jobs.enqueue(P, j.uid, hostname=HOST, gpus=[GPU]); st['nu_' + key] = j.uid; save(); new.append('nu_' + key)
        if g.get('LOCAL') and 'local_' + key not in st:
            j = api.jobs.create(P, W, {}, type='new_local_refine', title=f'{tag} route B: local refine {key}')
            api.jobs.connect(P, j.uid, 'particles', source_output_name='intersect', source_job_uid=st['set_' + key])
            api.jobs.connect(P, j.uid, 'volume', source_output_name='volume', source_job_uid=NU); api.jobs.connect(P, j.uid, 'mask', source_output_name='mask', source_job_uid=NU)
            api.jobs.enqueue(P, j.uid, hostname=HOST, gpus=[GPU]); st['local_' + key] = j.uid; save(); new.append('local_' + key)
RESULT = 'CREATED ' + json.dumps(new)
