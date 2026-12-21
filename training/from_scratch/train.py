"""Continue training Yusuf AI from an earlier checkpoint; CPU only."""
import argparse, json, random
from pathlib import Path
import torch
from torch import nn
from model import YusufGPT
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"training/output/yusuf-ai-10m"

def load_text():
    parts=[]
    corpus=ROOT/"training/corpus.txt"
    if corpus.exists(): parts.append(corpus.read_text(encoding="utf-8"))
    for name in ("seed.jsonl","lessons.jsonl"):
        path=ROOT/"training"/name
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                for m in json.loads(line).get("messages",[]):
                    if m.get("role")=="user": parts.append("\nKullanıcı: "+m.get("content",""))
                    elif m.get("role")=="assistant": parts.append("\nYusuf AI: "+m.get("content",""))
    text="\n".join(parts).strip()
    if len(text)<2000: raise RuntimeError("Eğitim metni çok kısa.")
    return text

def build_model(stoi,seq_len,resume):
    if not resume: return YusufGPT(len(stoi),max_seq=seq_len),stoi,0
    ck=torch.load(resume,map_location="cpu",weights_only=False)
    old=ck["stoi"]; cfg=ck["config"]
    if cfg["max_seq"]!=seq_len: raise ValueError("seq-len önceki modelle aynı olmalı.")
    merged=dict(old); nxt=max(merged.values())+1
    for ch in sorted(set(stoi)-set(merged)):
        if len(ch)==1: merged[ch]=nxt; nxt+=1
    model=YusufGPT(len(old),width=cfg["width"],layers=cfg["layers"],heads=cfg["heads"],max_seq=cfg["max_seq"])
    model.load_state_dict(ck["model"])
    if len(merged)>len(old):
        emb=nn.Embedding(len(merged),cfg["width"])
        nn.init.normal_(emb.weight,mean=0.0,std=0.02)
        with torch.no_grad(): emb.weight[:len(old)].copy_(model.token.weight)
        model.token=emb
        model.lm_head=nn.Linear(cfg["width"],len(merged),bias=False)
        model.lm_head.weight=model.token.weight
    return model,merged,int(cfg.get("training_steps",0))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=500); p.add_argument("--seq-len",type=int,default=256)
    p.add_argument("--batch-size",type=int,default=8); p.add_argument("--seed",type=int,default=43)
    p.add_argument("--resume",default="")
    a=p.parse_args(); random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    text=load_text(); chars=sorted(set(text))
    initial={c:i+4 for i,c in enumerate(chars)}
    initial.update({"<pad>":0,"<unk>":1,"<bos>":2,"<eos>":3})
    model,stoi,prior=build_model(initial,a.seq_len,a.resume)
    ids=torch.tensor([stoi.get(c,1) for c in text],dtype=torch.long)
    if len(ids)<a.seq_len+2: raise RuntimeError("Eğitim verisi kısa.")
    train=ids[:max(a.seq_len+2,int(len(ids)*.95))]
    model.to("cpu"); params=sum(x.numel() for x in model.parameters())
    print(f"Mod={'devam' if a.resume else 'sıfırdan'} | önceki_adım={prior} | parametre={params:,} | karakter={len(ids):,} | cihaz=CPU")
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4 if a.resume else 3e-4,weight_decay=.1)
    model.train()
    for step in range(1,a.steps+1):
        starts=torch.randint(0,len(train)-a.seq_len-1,(a.batch_size,))
        x=torch.stack([train[s:s+a.seq_len] for s in starts])
        y=torch.stack([train[s+1:s+a.seq_len+1] for s in starts])
        _,loss=model(x,y); opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step==1 or step%25==0: print(f"adım {step}/{a.steps} | kayıp {loss.item():.4f}",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"stoi":stoi,"config":{"vocab_size":len(stoi),"width":320,"layers":8,"heads":8,"max_seq":a.seq_len,"parameters":params,"training_steps":prior+a.steps,"training_characters":len(ids),"language":"Turkish","continued_from_checkpoint":bool(a.resume)}},OUT/"yusuf_ai.pt")
    (OUT/"vocab.json").write_text(json.dumps(stoi,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Model kaydedildi: {OUT/'yusuf_ai.pt'}")
if __name__=="__main__": main()
