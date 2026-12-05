"""Prefill disjoint cache partitions with the teacher's unbatched FP16 generator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import run_supplied as spec

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('partition', type=int, choices=(1, 2))
args = parser.parse_args()
ws = Path(__file__).resolve().parent
run = ws / 'run'
source = run / 'source/adapted'
while not (run / 'native/val/encoder_prompts.jsonl').is_file():
    time.sleep(3)
sys.path.insert(0, str(source))
import encoder
from runtime import LocalGenerator
import starter

prompts = {}
for cutoff in ('2021-05-01', '2021-07-01'):
    assets, *_ = starter.load_data(ws / 'data', cutoff, 60)
    for i in sorted(assets):
        prompts[encoder.paraphrase_prompt(encoder.source_text(assets[i]))] = None
prompts = list(prompts)
assert len(prompts) == 709
part = prompts[180:445] if args.partition == 1 else prompts[445:]
start = time.perf_counter()
model = LocalGenerator(spec.MODEL, spec.REVISION, 'cuda', True)
print(json.dumps({'partition': args.partition, 'model_load_s': time.perf_counter()-start,
                  'assigned': len(part), 'settings': model.metadata}), flush=True)
cache = run / 'generation_cache'
new = 0
start = time.perf_counter()
for prompt in reversed(part):
    descriptor = {'prompt': prompt, 'settings': model.metadata, 'max_new_tokens': 160}
    key = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
    file = cache / (key + '.json')
    if file.exists():
        continue
    value = model.generate(prompt, max_new_tokens=160)
    tmp = cache / (key + '.temp-' + str(args.partition))
    tmp.write_text(json.dumps(value, ensure_ascii=False)+'\n', encoding='utf-8')
    try:
        os.link(tmp, file)
        new += 1
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    if new and new % 25 == 0:
        print(f'partition={args.partition} generated={new}', flush=True)
print(json.dumps({'partition': args.partition, 'completed': True, 'new': new,
                  'wall_seconds': time.perf_counter()-start}), flush=True)
