import json
R = '/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn/J4001raw/nu_consensus'
base = json.load(open(f'{R}/cryosparc_job.json'))
skip = ('random_seed', 'random_seed_default', 'compute_use_ssd', 'abinit_K')
P = {k: v for k, v in api.jobs.find_one('P17', base['abinit']).model_dump()['spec']['params'].items() if v is not None and k not in skip}
P['abinit_K'] = 4
job = api.jobs.create('P17', base['workspace'], P, type='homo_abinit', title='J4001raw: ab initio, 4 classes (junk removal)')
api.jobs.connect('P17', job.uid, 'particles', source_output_name='imported_particles', source_job_uid=base['import_particles'])
api.jobs.enqueue('P17', job.uid, hostname='hudson', gpus=[2])
json.dump({'abinit_k4': job.uid}, open(f'{R}/junk_job.json', 'w'))
