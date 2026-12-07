"""Private immutable HF artifacts; remote state is verified before advancing manifest."""
from pathlib import Path
import json, tempfile, sqlite3, shutil, subprocess, os, base64
from .data import sha,atomic_json,load_json
class Remote:
    def __init__(self,token,namespace='roime81'):
        from huggingface_hub import HfApi
        self.api=HfApi(token=token); self.token=token; self.namespace=namespace; self.api.whoami()
    def repo(self,suffix,kind='model'):
        name=f'{self.namespace}/trimorious-22-bio-{suffix}'
        self.api.create_repo(name,repo_type=kind,private=True,exist_ok=True)
        if not self.api.repo_info(name,repo_type=kind).private: raise PermissionError('Refusing to upload development artifacts to public repository')
        return name
    def fetch(self,repo,path,revision,kind='model',cache_dir=None):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo,path,revision=revision,repo_type=kind,token=self.token,cache_dir=cache_dir))
    def commit(self,repo,files,kind='model',message='Trimorious 2.2 verified artifacts'):
        from huggingface_hub import CommitOperationAdd
        if not self.api.repo_info(repo,repo_type=kind).private: raise PermissionError('Private repository required')
        result=self.api.create_commit(repo,repo_type=kind,operations=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(p)) for name,p in files.items()],commit_message=message)
        # Download immutable revision and compare bytes; this is bandwidth intensive by design.
        for name,p in files.items():
            downloaded=self.fetch(repo,name,result.oid,kind)
            if sha(downloaded)!=sha(p): raise IOError('Remote checksum mismatch '+name)
        print('VERIFIED',repo,result.oid,flush=True); return result.oid
    def checkpoint(self,p,manifest):
        repo=self.repo('checkpoints'); name='runs/'+manifest['identity']['run_id']+'/'+p.name
        rev=self.commit(repo,{name:p})
        pointer=dict(manifest,remote_path=name,remote_revision=rev)
        with tempfile.TemporaryDirectory() as td:
            q=Path(td)/'latest.json'; atomic_json(q,pointer)
            self.commit(repo,{'runs/'+manifest['identity']['run_id']+'/latest.json':q})
        return pointer
    def latest(self,run_id,revision='main'):
        repo=self.repo('checkpoints'); pointer=load_json(self.fetch(repo,'runs/'+run_id+'/latest.json',revision)); p=self.fetch(repo,pointer['remote_path'],pointer['remote_revision'])
        if sha(p)!=pointer['sha256']: raise IOError('Remote checkpoint checksum failure')
        return p,pointer
    def corpus(self,root):
        root=Path(root); suffix='corpus' if root.name=='foundation' else 'corpus-'+root.name
        repo=self.repo(suffix,'dataset'); db=sqlite3.connect(root/'index.sqlite')
        rows=db.execute('SELECT name,digest,redistribute FROM shards ORDER BY name').fetchall(); db.close()
        if not rows or not all(r[2] for r in rows): raise PermissionError('Corpus includes nonredistributable shards; retain in approved durable storage only')
        # Local verification ledger avoids re-downloading every old shard on every commit.
        ledger_path=root/'remote_corpus_sync.json'; ledger=load_json(ledger_path) if ledger_path.exists() else {'repo':repo,'shards':{}}
        if ledger['repo']!=repo: raise ValueError('Corpus ledger repository mismatch')
        existing=set(self.api.list_repo_files(repo,repo_type='dataset')); revision=self.api.repo_info(repo,repo_type='dataset').sha
        additions={}; checked={}
        for name,digest,_ in rows:
            remote_name='shards/'+name
            if remote_name in existing and ledger['shards'].get(name)==digest: continue
            path=root/name; assert sha(path)==digest
            if remote_name in existing:
                if sha(self.fetch(repo,remote_name,revision,'dataset'))!=digest: raise IOError('Existing remote shard mismatch')
                checked[name]=digest
            else: additions[remote_name]=path; checked[name]=digest
        # Shards + source cursor index in one atomic HF commit, then verify bytes at that revision.
        additions['index.sqlite']=root/'index.sqlite'
        revision=self.commit(repo,additions,'dataset')
        ledger['shards'].update(checked);ledger['revision']=revision;atomic_json(ledger_path,ledger)
        return revision
    def recover_corpus(self,root,revision):
        root=Path(root); root.mkdir(parents=True,exist_ok=True)
        if (root/'index.sqlite').exists(): raise FileExistsError('Recover into empty corpus directory')
        suffix='corpus' if root.name=='foundation' else 'corpus-'+root.name
        repo=self.repo(suffix,'dataset'); idx=self.fetch(repo,'index.sqlite',revision,'dataset')
        with sqlite3.connect(idx) as db: rows=db.execute('SELECT name,digest FROM shards').fetchall()
        for name,digest in rows:
            p=self.fetch(repo,'shards/'+name,revision,'dataset'); assert sha(p)==digest; shutil.copyfile(p,root/name)
        shutil.copyfile(idx,root/'index.sqlite'); atomic_json(root/'remote_corpus_sync.json',{'repo':repo,'revision':revision,'shards':dict(rows)})

def github_sync(source,token,worktree,branch='bio-2.2'):
    # No credentials in URL or git config. HTTP authorization via child environment only.
    worktree=Path(worktree); url='https://github.com/roime81/trimorious-2.1-bio.git'
    env=os.environ.copy(); env.update(GIT_TERMINAL_PROMPT='0',GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='http.https://github.com/.extraheader',GIT_CONFIG_VALUE_0='AUTHORIZATION: basic '+base64.b64encode(('x-access-token:'+token).encode()).decode())
    def git(*args,cwd=None): return subprocess.run(['git',*args],cwd=cwd,env=env,check=True,capture_output=True,text=True).stdout.strip()
    if not worktree.exists(): git('clone',url,str(worktree))
    if git('remote','get-url','origin',cwd=worktree)!=url: raise ValueError('Unexpected git origin')
    if git('status','--porcelain',cwd=worktree): raise ValueError('Existing worktree has uncommitted changes')
    git('fetch','origin',cwd=worktree)
    branches=git('branch','-r',cwd=worktree).splitlines()
    local_branches=git('branch','--list',branch,cwd=worktree)
    if local_branches:
        git('checkout',branch,cwd=worktree)
        if any(b.strip()=='origin/'+branch for b in branches):git('merge','--ff-only','origin/'+branch,cwd=worktree)
    elif any(b.strip()=='origin/'+branch for b in branches):git('checkout','-b',branch,'origin/'+branch,cwd=worktree)
    else:git('checkout','-b',branch,cwd=worktree)
    dest=worktree/'bio22'; dest.mkdir(exist_ok=True)
    for p in [*Path(source).glob('*.py'),*Path(source).glob('*.ipynb')]: shutil.copyfile(p,dest/p.name)
    for name in ('README.md','requirements.txt'):
        p=Path(source)/name
        if p.exists(): shutil.copyfile(p,dest/name)
    git('add','bio22',cwd=worktree)
    if git('status','--porcelain',cwd=worktree):
        git('-c','user.name=Trimorious Research','-c','user.email=trimorious@users.noreply.github.com','commit','-m','Trimorious BIO 2.2 consolidated pipeline',cwd=worktree)
    git('push','origin',branch,cwd=worktree); local=git('rev-parse','HEAD',cwd=worktree); remote=git('ls-remote','origin','refs/heads/'+branch,cwd=worktree).split()[0]
    assert local==remote; return local
