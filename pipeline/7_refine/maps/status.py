# Status counts of every job in D/cs/state.json (exec'd in `cryosparcm cli`; globals api, D, PROJ)
import json, collections
st = json.load(open(D + 'cs/state.json')); c = collections.Counter(); bad = []
for k, u in st.items():
    s = api.jobs.find_one(globals().get('PROJ', 'P17'), u).model_dump(mode='json')['status']; c[k.split('_')[0] + ':' + s] += 1
    if s in ('failed', 'killed'): bad.append(k + ':' + u)
RESULT = json.dumps(dict(c)) + ' BAD ' + ' '.join(bad)
