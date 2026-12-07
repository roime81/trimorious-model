"""Rights-reviewed, batched BPE, immutable document shards, exact token-budget sampling."""
import os,json,hashlib,sqlite3,math,time
from pathlib import Path
import numpy as np
MIX={'general_knowledge':20,'scientific_literature':25,'mathematics':25,'programming':10,'engineering':10,'multilingual':10}
TARGET=10_000_000_000

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f: json.dump(obj,f,indent=2,sort_keys=True); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def load_json(path): return json.loads(Path(path).read_text())
def quotas(n,mix=MIX):
    # Largest remainder, deterministic tie break, exact sum for any milestone.
    assert sum(mix.values())==100 and set(mix)==set(MIX)
    q={k:n*v//100 for k,v in mix.items()}
    for k in sorted(mix,key=lambda k:-(n*mix[k]%100))[:n-sum(q.values())]: q[k]+=1
    return q

def source_manifest(path):
    p=Path(path); m=load_json(p)
    if m.get('review_complete') is not True or not m.get('files'): raise ValueError('Approved nonempty source manifest required')
    out=[]; seen=set()
    for r in m['files']:
        f=Path(r['path']); f=f if f.is_absolute() else p.parent/f
        if r.get('rights_reviewed') is not True or r.get('allow_training') is not True or not r.get('license') or not r.get('source_url'): raise ValueError('Source rights/provenance incomplete')
        digest=sha(f)
        if digest!=r.get('sha256') or digest in seen: raise ValueError('Source checksum mismatch or duplicate')
        seen.add(digest); out.append((f,r,digest))
    return out

def reviewed_record(raw,src):
    d=json.loads(raw)
    if d.get('rights_reviewed') is not True or d.get('allow_training') is not True or d.get('synthetic',False): raise ValueError('Unapproved or synthetic foundation record')
    domain=d.get('mix_category'); text=d.get('text','')
    if domain not in MIX or not isinstance(text,str) or not text.strip() or not d.get('id') or not d.get('source_url') or not d.get('license'): raise ValueError('Invalid domain/text/provenance')
    # Normalized exact dedup; near-duplicate detection remains a separate corpus audit.
    if len(text)>2_000_000: raise ValueError('Document >2M characters: segment upstream with provenance')
    key=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
    split='validation' if int(key[:8],16)%100==0 else 'train'
    meta={k:d[k] for k in ('id','source_url','license','mix_category')}; meta.update(hash=key,split=split,redistribute=bool(src.get('allow_tokenized_redistribution') and d.get('allow_tokenized_redistribution')))
    return text,meta

def tokenizer_train(manifest,dest,max_chars=50_000_000):
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True); p=dest/'tokenizer.json'
    if p.exists(): raise FileExistsError('Tokenizer frozen; use a new lineage for retraining')
    tok=Tokenizer(models.BPE(unk_token='<unk>')); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel()
    sources=source_manifest(manifest)
    def samples():
        counts={k:0 for k in MIX}; caps=quotas(max_chars)
        for f,r,_ in sources:
            with f.open('rb') as stream:
                for line in stream:
                    text,m=reviewed_record(line,r)
                    # Exclude held-out data from tokenizer training.
                    k=m['mix_category']
                    if m['split']!='train' or counts[k]>=caps[k]: continue
                    text=text[:caps[k]-counts[k]]; counts[k]+=len(text); yield text
                    if all(counts[k]>=caps[k] for k in MIX): return
    trainer=trainers.BpeTrainer(vocab_size=32768,min_frequency=2,special_tokens=['<pad>','<bos>','<eos>','<unk>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(samples(),trainer=trainer); validate_tokenizer(tok,32768)
    tmp=dest/'tokenizer.tmp'; tok.save(str(tmp)); os.replace(tmp,p); tok.model.save(str(dest))
    atomic_json(dest/'tokenizer_config.json',{'tokenizer_class':'PreTrainedTokenizerFast','model_max_length':2048,'bos_token':'<bos>','eos_token':'<eos>','pad_token':'<pad>','unk_token':'<unk>'})
    atomic_json(dest/'special_tokens_map.json',{'bos_token':'<bos>','eos_token':'<eos>','pad_token':'<pad>','unk_token':'<unk>'})
    return tok

def validate_tokenizer(tok,vocab=32768):
    assert tok.get_vocab_size()==vocab, f'actual vocabulary {tok.get_vocab_size()} != {vocab}; more diverse training text needed'
    for s in ['<pad>','<bos>','<eos>','<unk>']: assert tok.token_to_id(s) is not None
    for s in ['Hello world!','  x = x**2\n','∫₀¹ x² dx = ⅓','def f(x):\n    return x+1','Sains dan kejuruteraan Malaysia','中文 ไทย العربية 😀','ΔG = ΔH − TΔS']:
        ids=tok.encode(s,add_special_tokens=False).ids
        assert tok.token_to_id('<unk>') not in ids and tok.decode(ids,skip_special_tokens=False)==s,repr(s)

def open_index(root,tokenizer_hash):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); db=sqlite3.connect(root/'index.sqlite')
    db.execute('PRAGMA journal_mode=DELETE'); db.execute('PRAGMA synchronous=FULL')
    db.executescript('''CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS cursors(source TEXT PRIMARY KEY,pos INTEGER NOT NULL,done INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY,hash TEXT UNIQUE,domain TEXT,split TEXT,shard TEXT,off INTEGER,n INTEGER,provenance TEXT); CREATE INDEX IF NOT EXISTS doc_stream ON docs(domain,split,id); CREATE TABLE IF NOT EXISTS shards(name TEXT PRIMARY KEY,digest TEXT,redistribute INTEGER);''')
    prior=db.execute("SELECT v FROM meta WHERE k='tokenizer'").fetchone()
    if prior and prior[0]!=tokenizer_hash: raise ValueError('Tokenizer changed: new corpus lineage required')
    db.execute("INSERT OR IGNORE INTO meta VALUES('tokenizer',?)",(tokenizer_hash,)); db.commit(); return db

def prepare(manifest,tok,tokenizer_hash,root,batch_docs=128,shard_targets=10_000_000,max_batches=0,on_commit=None):
    # Read source once per preparation pass; resume via byte cursor. Native Rust tokenizer batches use CPU threads.
    root=Path(root); db=open_index(root,tokenizer_hash); sources=source_manifest(manifest); batches=0
    bos,eos=tok.token_to_id('<bos>'),tok.token_to_id('<eos>')
    assert 0<=bos<65536 and 0<=eos<65536
    for f,src,source in sources:
        prior=db.execute('SELECT pos,done FROM cursors WHERE source=?',(source,)).fetchone()
        pos,done=prior or (0,0)
        if done: continue
        with f.open('rb') as stream:
            stream.seek(pos)
            while True:
                start=stream.tell(); clock=time.perf_counter(); entries=[]; pending=set(); raw_count=0; finished=False
                # Accumulate one bounded shard, with many tokenization batches and exact dedup.
                arrays=[]; metas=[]; offset=0; target_count=0
                while target_count<shard_targets and raw_count<8192:
                    entries=[]; chars=0
                    for _ in range(batch_docs):
                        line_pos=stream.tell(); line=stream.readline()
                        if not line: finished=True; break
                        text,m=reviewed_record(line,src)
                        if entries and chars+len(text)>4_000_000:
                            stream.seek(line_pos); break
                        raw_count+=1
                        if m['hash'] in pending or db.execute('SELECT 1 FROM docs WHERE hash=?',(m['hash'],)).fetchone(): continue
                        pending.add(m['hash']); entries.append((text,m)); chars+=len(text)
                    if entries:
                        encoded=tok.encode_batch([v[0] for v in entries],add_special_tokens=False)
                        for enc,(_,m) in zip(encoded,entries):
                            ids=[bos]+enc.ids+[eos]
                            if max(ids)>=tok.get_vocab_size(): raise ValueError('Token outside vocabulary')
                            a=np.asarray(ids,dtype='<u2'); arrays.append(a); metas.append((m,offset,len(a))); offset+=len(a); target_count+=len(a)-1
                    if finished: break
                end=stream.tell(); name=f'{source[:20]}-{start:016x}.bin'; path=root/name
                if arrays:
                    tmp=path.with_suffix('.tmp')
                    with tmp.open('wb') as out:
                        for a in arrays: out.write(a.tobytes())
                        out.flush(); os.fsync(out.fileno())
                    os.replace(tmp,path); digest=sha(path)
                    with db:
                        db.execute('INSERT INTO shards VALUES(?,?,?)',(name,digest,int(all(m['redistribute'] for m,_,_ in metas))))
                        db.executemany('INSERT INTO docs(hash,domain,split,shard,off,n,provenance) VALUES(?,?,?,?,?,?,?)',[(m['hash'],m['mix_category'],m['split'],name,o,n,json.dumps(m,sort_keys=True)) for m,o,n in metas])
                        db.execute('INSERT OR REPLACE INTO cursors VALUES(?,?,?)',(source,end,int(finished)))
                else:
                    with db: db.execute('INSERT OR REPLACE INTO cursors VALUES(?,?,?)',(source,end,int(finished)))
                batches+=1; print('corpus batch',batches,'docs',len(metas),'targets',target_count,'targets/sec',round(target_count/max(time.perf_counter()-clock,1e-9),1),'source bytes',end,flush=True)
                if on_commit: on_commit()
                if max_batches and batches>=max_batches: db.close(); return
                if finished: break
    db.close()

def inventory(root):
    with sqlite3.connect(Path(root)/'index.sqlite') as db:
        return {f'{d}/{s}':{'documents':n,'targets':int(t or 0)} for d,s,n,t in db.execute('SELECT domain,split,count(*),sum(n-1) FROM docs GROUP BY domain,split')}

def corpus_identity(root):
    # Include immutable document order and source cursors; append changes identity.
    return sha(Path(root)/'index.sqlite')

class Stream:
    def __init__(self,root,split='train',state=None):
        self.root=Path(root); self.db=sqlite3.connect(self.root/'index.sqlite'); self.split=split
        self.state=state or {k:[0,0] for k in MIX}; self.cache={}
    def close(self): self.cache.clear(); self.db.close()
    def take(self,domain,n,state):
        doc_id,offset=state[domain]
        row=self.db.execute('SELECT id,shard,off,n FROM docs WHERE domain=? AND split=? AND id>=? ORDER BY id LIMIT 1',(domain,self.split,doc_id)).fetchone()
        if row is None: raise EOFError(f'{domain}/{self.split} exhausted; add approved data, no replay')
        i,shard,off,length=row
        if i!=doc_id: offset=0
        size=min(n,length-1-offset)
        if size<=0: raise RuntimeError('Invalid cursor')
        if shard not in self.cache:
            digest=self.db.execute('SELECT digest FROM shards WHERE name=?',(shard,)).fetchone()[0]
            if sha(self.root/shard)!=digest: raise IOError('Shard checksum mismatch: '+shard)
            if len(self.cache)>=8: self.cache.pop(next(iter(self.cache)))
            self.cache[shard]=np.memmap(self.root/shard,dtype='<u2',mode='r')
        a=np.array(self.cache[shard][off+offset:off+offset+size+1],dtype=np.int64)
        state[domain]=[i+1,0] if offset+size==length-1 else [i,offset+size]
        return a[:-1],a[1:]

def prefix_signature(root,max_id=None):
    with sqlite3.connect(Path(root)/'index.sqlite') as db:
        if max_id is None: max_id=db.execute('SELECT coalesce(max(id),0) FROM docs').fetchone()[0]
        h=hashlib.sha256()
        for row in db.execute('SELECT d.id,d.hash,d.domain,d.split,d.shard,d.off,d.n,s.digest FROM docs d JOIN shards s ON d.shard=s.name WHERE d.id<=? ORDER BY d.id',(max_id,)):
            h.update(json.dumps(row,separators=(',',':')).encode()+b'\n')
        return {'max_id':max_id,'digest':h.hexdigest()}
