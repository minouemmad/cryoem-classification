import json, os
R = globals().get('RES', '/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn')
N = f'{R}/{NAME}/nu_consensus'
state = f'{N}/cryosparc_job.json'
if os.path.exists(state):
    RESULT = 'exists: ' + open(state).read()
else:
    skip = ('random_seed', 'random_seed_default', 'compute_use_ssd')
    ref = lambda p, j: {k: v for k, v in api.jobs.find_one(p, j).model_dump()['spec']['params'].items() if v is not None and k not in skip}
    P_ab, P_homo, P_bp, P_nu = ref('P17', 'J1841'), ref('P7', 'J399'), ref('P7', 'J825'), ref('P17', 'J452')
    os.makedirs(N, exist_ok=True)
    W = api.workspaces.create(PROJECT, title=f'{NAME}: first stack, ab initio -> homo -> NU').uid
    mk = lambda p, t, ti: api.jobs.create(PROJECT, W, p, type=t, title=f'{NAME}: {ti}')
    imp = mk({'particle_meta_path': STACK, 'particle_blob_path': '/', 'blob_exists': True, 'ctf_exists': True, 'location_exists': True, 'alignments3D_exists': False, 'enable_validation': True}, 'import_particles', 'particles (2D-selected, before any 3D classification)')
    ab = mk(P_ab, 'homo_abinit', 'ab initio, 1 class')
    homo = mk(P_homo, 'homo_refine_new', 'homogeneous refinement')
    bp = mk(P_bp, 'homo_reconstruct', 'backprojection of homo-refine poses')
    nu = mk(P_nu, 'nonuniform_refine_new', 'NU consensus (poses)')
    conn = lambda j, slot, out, src: api.jobs.connect(PROJECT, j.uid, slot, source_output_name=out, source_job_uid=src.uid)
    conn(ab, 'particles', 'imported_particles', imp)
    conn(homo, 'particles', 'imported_particles', imp); conn(homo, 'volume', 'volume_class_0', ab)
    conn(bp, 'particles', 'particles', homo)
    conn(nu, 'particles', 'particles', homo); conn(nu, 'volume', 'volume', bp)
    for k in ('location_exists', 'alignments3D_exists', 'enable_validation'):
        api.jobs.clear_param(PROJECT, imp.uid, k)
    d = dict(project=PROJECT, workspace=W, import_particles=imp.uid, abinit=ab.uid, homo=homo.uid, backproject=bp.uid, nu=nu.uid)
    json.dump(d, open(state, 'w'), indent=1)
    RESULT = json.dumps(d)
