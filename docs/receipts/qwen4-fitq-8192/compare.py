"""Check the paired Japanese FITQ runs and print medians: python3 compare.py requests.csv"""
import csv
from statistics import median
import sys


def compare(file):
    runs = {}
    for row in csv.DictReader(file):
        run = runs.setdefault(row['run'], {})
        key = row['prompt_sha256']
        if not key or key in run or int(row['cached_tokens']):
            raise ValueError(f'invalid, duplicate or cached prompt in {row["run"]}: {key}')
        run[key] = row

    ref = runs['standalone-repeat']
    writing = {key for key, row in ref.items() if row['retrieval'] == '0'}
    if len(ref) != 22 or len(writing) != 20:
        raise ValueError('expected 20 writing prompts and two retrieval probes')
    for name in ('standalone', 'standalone-repeat', 'optimized', 'optimized-repeat', 'llama.cpp'):
        run = runs[name]
        if run.keys() != (writing if name in ('standalone', 'llama.cpp') else ref.keys()):
            raise ValueError(f'unpaired prompts: {name}')
        for key, row in run.items():
            fields = ['input_tokens', 'output_tokens', 'warmup', 'retrieval']
            if name != 'llama.cpp':
                fields.extend(['token_ids_sha256', 'output_sha256'])
            if any(not row[k] or row[k] != ref[key][k] for k in fields):
                raise ValueError(f'mismatch: {name} {key}')
        for n in ('512', '4096'):
            timed = [r for r in run.values() if r['input_tokens'] == n and r['warmup'] == r['retrieval'] == '0']
            if len(timed) != 8 or any(r['output_tokens'] != '256' for r in timed):
                raise ValueError(f'incomplete panel: {name} {n}')
            speed = median(float(r['decode_tps']) for r in timed)
            ttft = median(float(r['ttft_ms']) for r in timed)
            print(f'{name:18} {n:>4}  {speed:.2f} tok/s  {ttft:.1f} ms TTFT')


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8', newline='') as file:
        compare(file)
