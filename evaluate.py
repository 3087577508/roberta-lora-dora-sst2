"""Score all selected checkpoints only after the full grid is locked."""
import json
import gc
import pandas as pd
import torch
from guard import check


def evaluate(root,rows,tok,revision):
    from run import build,encode,score,atomic,digest,METHODS,SEEDS
    from analyze import report
    assert rows==json.loads((root/'locked.json').read_text())
    assert {(r['method'],r['budget'],r['seed']) for r in rows}=={
        (m,b,s) for m in METHODS for b in [8,16] for s in SEEDS}
    from prepare import locked_development, REVISIONS
    if revision != REVISIONS["data"]:
        raise ValueError("Dataset revision mismatch")
    path = locked_development(root)
    test=pd.read_parquet(path)
    assert len(test)==872 and test.idx.is_unique and set(test.label)=={0,1}
    ds=encode(tok,test)
    output=[]
    for row in rows:
        m,b,s=row['method'],row['budget'],row['seed']
        d=root/f'{m}-{b}-{s}'
        check(d.name,True)
        model=build(m,b,s)
        from run import restore
        restore(model,torch.load(d/'best.pt',map_location='cpu',weights_only=True))
        metrics,p=score(model,ds,d.name)
        atomic(d/'predictions.csv',test.assign(pred=p.argmax(1),positive=p[:,1],negative=p[:,0]))
        output.append({**row,**metrics,'development_sha256':digest(path)})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    atomic(root/'metrics.csv',output)
    report(root)
