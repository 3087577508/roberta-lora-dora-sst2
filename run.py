"""Paired SST-2 experiments. Execute from the project directory."""
import os, sys, json, time, hashlib, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, set_seed, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from guard import check, STOP
import math, psutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

MODEL = 'assets/model'
GPU = torch.cuda.is_available()
METHODS = ['uniform','early','late','dora']
SEEDS = [42,123,2026]

def ranks(m,b):
    a = [3*b//2]*6 + [b//2]*6
    return dict(uniform=[b]*12,early=a,late=a[::-1],dora=[b-1,b]*6)[m]

def build(m,b,s):
    set_seed(s)
    base = AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=2)
    pattern = {f'roberta.encoder.layer.{i}.attention.self.{q}':r
               for i,r in enumerate(ranks(m,b)) for q in ['query','value']}
    cfg = LoraConfig(task_type='SEQ_CLS',r=b,lora_alpha=2*b,
        target_modules=['query','value'],modules_to_save=['classifier'],
        rank_pattern=pattern,alpha_pattern={k:2*v for k,v in pattern.items()},
        use_dora=m=='dora',lora_dropout=.05,bias='none')
    model = get_peft_model(base,cfg)
    for name,r in pattern.items():
        mod = base.get_submodule(name)
        assert mod.r['default']==r and mod.scaling['default']==2
        assert mod.use_dora['default']==(m=='dora')
    p = {n:v.numel() for n,v in model.named_parameters() if v.requires_grad}
    assert all('lora_' in n or 'classifier' in n for n in p)
    assert sum(v for n,v in p.items() if 'lora_' in n)==b*36864
    assert sum(p.values())==b*36864+592130
    assert len([x for x in model.modules() if hasattr(x,'lora_A')])==24
    assert base.config.model_type=='roberta' and base.config.num_hidden_layers==12
    return model.cuda()

BATCH = 32
ROOT = Path('results')


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    if path.suffix=='.pt':
        torch.save(obj,tmp)
    elif path.suffix=='.csv':
        pd.DataFrame(obj).to_csv(tmp,index=False)
    else:
        tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def encode(tok, df):
    # Avoid large tokenization peaks on a shared laptop.
    rows=[]
    for i in range(0,len(df),512):
        rows.extend(tok(df.sentence.iloc[i:i+512].tolist(),truncation=True,max_length=128)['input_ids'])
    ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in rows],batch_first=True,padding_value=1)
    return ids,torch.tensor(df.label.to_numpy(),dtype=torch.long)


def data(mode,root,tok):
    df=pd.read_parquet('assets/train.parquet')
    assert len(df)==67349 and set(df.label)=={0,1} and df.idx.is_unique
    def split():
        a,c=train_test_split(np.arange(len(df)),test_size=.1,random_state=42,stratify=df.label)
        # Move shared strings into training, exchanging same-label singleton rows.
        key=df.sentence.str.lower().str.split().str.join(' ')
        shared=key.iloc[c].isin(set(key.iloc[a])).to_numpy()
        single=~key.duplicated(keep=False).to_numpy()
        y=df.label.to_numpy()
        for label in [0,1]:
            take=np.flatnonzero(shared & (y[c]==label))
            give=np.flatnonzero(single[a] & (y[a]==label))[-len(take):] if len(take) else []
            if len(take):
                a[give],c[take]=c[take].copy(),a[give].copy()
        assert not set(key.iloc[c]).intersection(key.iloc[a])
        return a,c
    tr,va=split()
    assert not np.intersect1d(tr,va).size and all(np.array_equal(a,b) for a,b in zip((tr,va),split()))
    assert abs(df.label.iloc[tr].mean()-df.label.iloc[va].mean())<.001
    assert len(np.unique(np.r_[tr,va]))==len(df)
    if mode=='smoke': tr,va=tr[:128],va[:32]
    if mode=='pilot': tr,va=tr[:2000],va[:500]
    np.savez(root/'split.npz',train=tr,validation=va)
    print('Split',len(tr),len(va),'shared exact strings',len(set(df.sentence.iloc[tr]) & set(df.sentence.iloc[va])))
    return encode(tok,df.iloc[tr]),encode(tok,df.iloc[va])


def batch(dataset,index):
    ids,y=dataset
    x=ids[index]
    x=x[:,:int((x!=1).sum(1).max())].cuda()
    return dict(input_ids=x,attention_mask=x.ne(1).long(),labels=y[index].cuda())


@torch.no_grad()
def score(model,dataset,tag):
    model.eval()
    out=[]
    for i in range(0,len(dataset[1]),32):
        check(tag)
        with torch.autocast('cuda',torch.bfloat16):
            out.append(model(**batch(dataset,slice(i,i+32))).logits.float())
    logits=torch.cat(out)
    assert torch.isfinite(logits).all()
    y=dataset[1]
    prob=logits.softmax(-1).cpu().numpy()
    pred=prob.argmax(1)
    return dict(accuracy=float((pred==y.numpy()).mean()),f1=float(f1_score(y,pred,zero_division=0)),
                loss=torch.nn.functional.cross_entropy(logits.cpu(),y).item()),prob


def restore(model,state):
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert params.keys()==state.keys()
    with torch.no_grad():
        for n,p in params.items(): p.copy_(state[n])


def train(d,m,b,s,trainset,val,epochs,verify):
    check(d.name,True)
    model=build(m,b,s)
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    head=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for n,p in params.items() if 'classifier' in n)).hexdigest()
    adapter=sum(p.numel() for n,p in params.items() if 'lora_' in n)
    total=sum(p.numel() for p in params.values())
    per=math.ceil(len(trainset[1])/32)
    steps=per*epochs
    def optimizer():
        groups=[dict(params=[p for p in params.values() if (p.ndim>1)==decay],
                     weight_decay=.01 if decay else 0.) for decay in (True,False)]
        opt=torch.optim.AdamW(groups,lr=.0002,fused=True)
        return opt,get_linear_schedule_with_warmup(opt,math.ceil(.06*steps),steps)
    opt,sched=optimizer()
    set_seed(s)
    start,elapsed,peak,best,best_step,history,resumes=0,0,0,-1,0,[],0
    def recover(path):
        state=torch.load(path,map_location='cpu',weights_only=True)
        restore(model,state['params'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'])
        return state['progress']
    files=sorted(d.glob('step-*.pt'),reverse=True)
    for path in files:
        try:
            start,elapsed,peak,best,best_step,history,resumes=recover(path)
            resumes+=1
            break
        except (EOFError,RuntimeError,OSError) as e:
            print('Unreadable checkpoint',path,e)
    else:
        if files: raise RuntimeError('No valid checkpoint')
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    order_hash=hashlib.sha256()
    print('Training',d,'from',start,'of',steps)
    for epoch in range(epochs):
        order=np.random.default_rng(s+epoch).permutation(len(trainset[1]))
        order_hash.update(order.tobytes())
        model.train()
        for j in range(per):
            step=epoch*per+j+1
            if step<=start: continue
            check(d.name)
            idx=order[32*j:32*j+32]
            opt.zero_grad(set_to_none=True)
            loss=0.
            for i in range(0,len(idx),BATCH):
                part=idx[i:i+BATCH]
                with torch.autocast('cuda',torch.bfloat16):
                    value=model(**batch(trainset,part)).loss*len(part)/len(idx)
                value.backward()
                loss+=value.detach()
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            assert torch.isfinite(loss)
            if step==3 or (verify and step==4):
                assert all((p.grad is not None)==p.requires_grad for p in model.parameters())
                rows=[]
                for n,p in params.items():
                    g=p.grad.norm().item()
                    assert 0<g<math.inf,n
                    mod=model.get_base_model().get_submodule(n.split('.lora_')[0].removeprefix('base_model.model.')) if 'lora_' in n else None
                    rows.append(dict(name=n,count=p.numel(),gradient_norm=g,step=step,
                                     rank=mod.r['default'] if mod else None,alpha=mod.lora_alpha['default'] if mod else None))
                atomic(d/'gradients.csv',rows)
            row=dict(step=step,epoch=epoch+1,loss=loss.item(),grad_norm=norm.item(),lr=sched.get_last_lr()[0])
            opt.step()
            sched.step()
            if step%per==0:
                metrics,_=score(model,val,d.name)
                row.update({'eval_'+k:v for k,v in metrics.items()})
                if metrics['accuracy']>best:
                    best,best_step=metrics['accuracy'],step
                    atomic(d/'best.pt',{n:p.detach().cpu() for n,p in params.items()})
            history.append(row)
            if step%50==0 or step%per==0 or (verify and step==3):
                torch.cuda.synchronize()
                peak=max(peak,torch.cuda.max_memory_allocated()/2**30)
                progress=(step,elapsed+time.perf_counter()-t,peak,best,best_step,history,resumes)
                path=d/f'step-{step:06}.pt'
                atomic(path,dict(params={n:p.detach() for n,p in params.items()},opt=opt.state_dict(),
                                 sched=sched.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),progress=progress))
                atomic(d/'history.csv',history)
                for old in sorted(d.glob('step-*.pt'))[:-2]: old.unlink()
                print(d.name,step,round(progress[1],2),row)
                if verify and step==3:
                    expected=[p.detach().clone() for p in params.values()]
                    with torch.no_grad():
                        for p in params.values(): p.zero_()
                    opt,sched=optimizer()
                    assert recover(path)[0]==step and sched.last_epoch==step and len(opt.state)==len(params)
                    assert all(torch.equal(a,p) for a,p in zip(expected,params.values()))
    seconds=elapsed+time.perf_counter()-t
    restore(model,torch.load(d/'best.pt',weights_only=True,map_location='cpu'))
    assert score(model,val,d.name)[0]['accuracy']==best
    row=dict(method=m,budget=b,seed=s,adapter=adapter,total=total,val=best,best_step=best_step,
             steps=steps,peak_GiB=peak,seconds=seconds,resumes=resumes,ranks=ranks(m,b),
             head=head,order=order_hash.hexdigest(),selected_sha256=digest(d/'best.pt'),
             examples_per_second=epochs*len(trainset[1])/seconds)
    atomic(d/'done.json',row)
    return row


def main(mode):
    assert mode in ('smoke','pilot','full')
    assert GPU and torch.cuda.is_bf16_supported() and 32%BATCH==0
    torch.set_num_threads(2)
    root=ROOT/mode
    root.mkdir(exist_ok=True,parents=True)
    check(mode,True)
    import transformers,peft
    grid=[[m,b,s] for b in ([8] if mode=='pilot' else [8,16])
          for s in (SEEDS if mode=='full' else [42]) for m in METHODS]
    config=dict(versions=json.loads(Path('assets/revisions.json').read_text(encoding='utf-8-sig')),
                torch=str(torch.__version__),peft=peft.__version__,transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,grid=grid,
                primary='accuracy',selection='earliest maximum tuning accuracy',batch=BATCH,
                hashes={str(x):digest(x) for x in [Path(__file__).resolve().relative_to(Path.cwd()),Path('guard.py'),
                       Path('assets/train.parquet'),*sorted(Path(MODEL).glob('*'))] if x.is_file()})
    manifest=root/'config.json'
    if manifest.exists(): assert json.loads(manifest.read_text())==config
    atomic(manifest,config)
    print(config)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    trainset,val=data(mode,root,tok)
    rows=[]
    for m,b,s in grid:
        d=root/f'{m}-{b}-{s}'
        d.mkdir(exist_ok=True)
        done=d/'done.json'
        if not done.exists():
            train(d,m,b,s,trainset,val,3 if mode=='full' else 1,mode=='smoke')
            gc.collect()
            torch.cuda.empty_cache()
        row=json.loads(done.read_text())
        assert digest(d/'best.pt')==row['selected_sha256']
        assert all((r['head'],r['order'])==(row['head'],row['order']) for r in rows if r['seed']==s)
        rows.append(row)
        atomic(root/'training.csv',rows)
    if mode=='pilot':
        print('Projected hours',sum(r['seconds'] for r in rows)*6*5685/63/3600)
    if mode=='full':
        assert len(rows)==24 and all(r['steps']==5685 for r in rows)
        atomic(root/'locked.json',rows)
        from evaluate import evaluate
        evaluate(root,rows,tok,config['versions']['data'])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    ROOT.mkdir(exist_ok=True)
    marker=ROOT/'active.json'
    if marker.exists():
        prev=json.loads(marker.read_text())
        if abs(prev['boot']-psutil.boot_time())>3:
            STOP.write_text('System restarted during training. Inspect hardware before resuming.')
        elif psutil.pid_exists(prev['pid']):
            raise RuntimeError('Another run is active')
    check('startup',True)
    atomic(marker,dict(pid=os.getpid(),boot=psutil.boot_time()))
    try:
        main(sys.argv[1] if len(sys.argv)>1 else 'smoke')
    except RuntimeError as error:
        if 'cuda' in str(error).lower(): STOP.write_text(str(error))
        raise
    finally:
        marker.unlink(missing_ok=True)
