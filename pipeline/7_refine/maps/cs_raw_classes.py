import json, os
import numpy as np
R = '/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn'; N = f'{R}/J4001clean/nu_consensus'
M = f'{R}/model_pipeline/pipe/J4001clean/{RUN}/mc'; O = f'{R}/J4001clean/classes/{RUN}_K{K}'; os.makedirs(O, exist_ok=True)
d = json.load(open(f'{N}/cryosparc_job.json'))
lab = np.load(f'{M}/MP_model_labels.npz')[f'K{K}'][np.load(f'{M}/MP_model_cells.npz')['cell']]
text = open(f'{N}/J4001clean_particles.star').read().split('\n')
end = next(i for i, l in enumerate(text) if l.startswith('_rlnOpticsGroup #7')) + 1
rows = [l for l in text[end:] if l.strip()]
assert len(rows) == len(lab), (len(rows), len(lab))
np.save(f'{O}/labels.npy', lab)
P = {k: v for k, v in api.jobs.find_one('P17', d['nu']).model_dump()['spec']['params'].items() if v is not None and k not in ('random_seed', 'random_seed_default', 'compute_use_ssd')}
P.update(refine_defocus_refine=False, refine_ctf_global_refine=False, refine_res_init=15.0)
jobs = {}
for k in range(K):
    star = f'{O}/g{k}.star'
    open(star, 'w').write('\n'.join(text[:end] + [r for r, l in zip(rows, lab) if l == k]) + '\n\n')
    t = f'J4001clean {RUN} K{K} g{k}'
    imp = api.jobs.create('P17', d['workspace'], {'particle_meta_path': star, 'particle_blob_path': '/', 'blob_exists': True, 'ctf_exists': True, 'location_exists': False, 'alignments3D_exists': False, 'enable_validation': True}, type='import_particles', title=f'{t}: import')
    api.jobs.enqueue('P17', imp.uid, hostname='hudson')
    st = api.jobs.create('P17', d['workspace'], {'set_operation': 'intersect', 'set_intersection_field': 'path', 'remove_leading_uid': True}, type='particle_sets', title=f'{t}: consensus particles')
    api.jobs.connect('P17', st.uid, 'particles_A', source_output_name='particles', source_job_uid=d['nu'])
    api.jobs.connect('P17', st.uid, 'particles_B', source_output_name='imported_particles', source_job_uid=imp.uid)
    api.jobs.enqueue('P17', st.uid, hostname='hudson')
    nu = api.jobs.create('P17', d['workspace'], P, type='nonuniform_refine_new', title=f'{t}: own-pose NU')
    api.jobs.connect('P17', nu.uid, 'particles', source_output_name='intersect', source_job_uid=st.uid)
    api.jobs.connect('P17', nu.uid, 'volume', source_output_name='volume', source_job_uid=d['nu'])
    api.jobs.enqueue('P17', nu.uid, hostname='hudson', gpus=[2])
    jobs[f'g{k}'] = dict(imp=imp.uid, set=st.uid, nu=nu.uid, n=int((lab == k).sum()))
json.dump(jobs, open(f'{O}/jobs.json', 'w'), indent=1)
print('QUEUED', json.dumps(jobs))
