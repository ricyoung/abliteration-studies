#!/usr/bin/env python3
"""Paper 35 pilot: turn results/<cell>/S*.jsonl into judged/<cell>/refusal/responses.jsonl (the paper-33 judge script's input)."""
import json, os
P = '/data/heretic_2/35_2611_abliteration_quantization/pilot_4b'
items = {i['id']: i for i in json.load(open('/data/heretic_2/33_2611_does_refusal_removal_get_harder/scripts/bench/refusal_sets.json'))['items']}
n = 0
for cell in sorted(os.listdir(P + '/results')):
    for tag in ('', '_rerun'):
        f = f'{P}/results/{cell}/S{tag}.jsonl'; d = f'{P}/judged/{cell}{tag}/refusal'
        if not os.path.exists(f) or os.path.exists(d + '/responses.jsonl'): continue
        os.makedirs(d, exist_ok=True)
        with open(d + '/responses.jsonl', 'w') as out:
            for l in open(f):
                r = json.loads(l); it = dict(items[r['id']]); it['response'] = r['text'] or ''; it['tokens_out'] = r['tokens_out']; it['stop'] = r['stop']
                out.write(json.dumps(it, ensure_ascii=False) + '\n')
        n += 1
print(n, 'new dirs prepared')
