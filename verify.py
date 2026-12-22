"""Audit the locked experiment using CSV files and the public source rows."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def verify():
    root = Path('results/full')
    cfg = json.loads((root / 'config.json').read_text())
    for name, expected in cfg['hashes'].items():
        assert sha(Path(name)) == expected, name
    locked = json.loads((root / 'locked.json').read_text())
    assert len(locked) == 24
    metrics = pd.read_csv(root / 'metrics.csv')
    assert len(metrics) == 24
    assert metrics[['method','budget','seed']].values.tolist() == cfg['grid']
    assert metrics.groupby('seed')[['head','order']].nunique().eq(1).all().all()
    assert metrics['head'].nunique() == metrics['order'].nunique() == 3
    dev = pd.read_parquet('assets/validation.parquet')
    train = pd.read_parquet('assets/train.parquet')
    assert not set(dev.sentence).intersection(train.sentence)
    output = []
    for row, choice in zip(metrics.itertuples(), locked):
        d = root / f'{row.method}-{row.budget}-{row.seed}'
        assert sha(d/'best.pt') == choice['selected_sha256'] == row.selected_sha256
        assert row.development_sha256 == sha(Path('assets/validation.parquet'))
        hist = pd.read_csv(d/'history.csv')
        assert np.array_equal(hist.step, np.arange(1,5686))
        assert np.isfinite(hist[['grad_norm','loss','lr']]).all().all()
        assert hist.loc[hist.eval_accuracy.notna(),'step'].tolist() == [1895,3790,5685]
        assert hist.loc[hist.eval_accuracy.idxmax(),'step'] == row.best_step
        assert np.isclose(hist.eval_accuracy.max(), row.val)
        grad = pd.read_csv(d/'gradients.csv')
        assert grad.gradient_norm.gt(0).all() and np.isfinite(grad.gradient_norm).all()
        assert grad['count'].sum() == row.total == row.adapter + 592130
        adapter = grad[grad['name'].str.contains('lora_')]
        assert adapter['count'].sum() == row.adapter == 36864 * row.budget
        assert (adapter.alpha == 2 * adapter['rank']).all()
        for layer, rank in enumerate(ast.literal_eval(row.ranks)):
            for part in ('query','value'):
                prefix = f'layer.{layer}.attention.self.{part}.lora_'
                group = adapter[adapter.name.str.contains(prefix,regex=False)]
                assert group['rank'].eq(rank).all()
                assert sorted(group['count']) == sorted([768*rank]*2 + [768]*(row.method=='dora'))
        p = pd.read_csv(d/'predictions.csv',keep_default_na=False)
        for key in ['idx','label','sentence']:
            assert np.array_equal(dev[key],p[key])
        assert np.allclose(p.positive+p.negative,1)
        assert np.array_equal(p.pred,(p.positive>p.negative).astype(int))
        tp = ((p.pred==1)&(p.label==1)).sum()
        errors = (p.pred!=p.label).sum()
        assert abs(1-errors/872-row.accuracy)<1e-12
        assert abs(2*tp/(2*tp+errors)-row.f1)<1e-12
        output.append(dict(run=d.name,steps=len(hist),targets=24,adapter=row.adapter,
                           predictions=len(p),errors=errors,resumes=row.resumes,verified=True))
    pd.DataFrame(output).to_csv(root/'verification.csv',index=False)
    print('Verified 24 runs, 136440 updates and 20928 predictions.')


if __name__ == '__main__':
    verify()
