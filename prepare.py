"""Fetch only the training resources at the recorded immutable revisions."""
from pathlib import Path
import json
import requests

assets=Path('assets')
rev=json.loads((assets/'revisions.json').read_text(encoding='utf-8-sig'))
model=assets/'model'
model.mkdir(exist_ok=True)
files={model/name:f"https://huggingface.co/FacebookAI/roberta-base/resolve/{rev['model']}/{name}"
       for name in ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json']}
files[assets/'train.parquet']=f"https://huggingface.co/datasets/nyu-mll/glue/resolve/{rev['data']}/sst2/train-00000-of-00001.parquet"
for path,url in files.items():
    if path.is_file(): continue
    tmp=path.with_suffix('.part')
    with requests.get(url,stream=True,timeout=120) as response:
        response.raise_for_status()
        with tmp.open('wb') as f:
            for chunk in response.iter_content(1024**2): f.write(chunk)
    tmp.replace(path)

# Restore a completed submission only after checking the entire selection lock.
import sys
import hashlib
if '--locked' in sys.argv:
    root = Path('results/full')
    locked = json.loads((root/'locked.json').read_text())
    assert len(locked)==24 and {(v['method'],v['budget'],v['seed']) for v in locked} == {
        (m,b,s) for m in ['uniform','early','late','dora'] for b in [8,16] for s in [42,123,2026]}
    for row in locked:
        run = root / "{method}-{budget}-{seed}".format(**row)
        assert row['steps']==5685
        assert hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()==row['selected_sha256']
    target=assets/'validation.parquet'
    if not target.exists():
        url=f"https://huggingface.co/datasets/nyu-mll/glue/resolve/{rev['data']}/sst2/validation-00000-of-00001.parquet"
        response=requests.get(url,timeout=120)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest()=='a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b'
        target.write_bytes(response.content)
