"""Evaluate new candidate using unchanged full-benchmark protocol, with download retries."""
import os,re,time
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
import full_benchmark as full
from huggingface_hub import snapshot_download
rev=os.environ["MATH_CANDIDATE_SHA"]
assert re.fullmatch(r"[0-9a-f]{40}",rev)
full.REVISIONS={"math_candidate":rev}
def download_retry(*args,**kwargs):
    for i in range(3):
        try:return snapshot_download(*args,**kwargs,max_workers=2,etag_timeout=60)
        except Exception:
            if i==2:raise
            time.sleep(5*(i+1))
full.snapshot_download=download_retry
if __name__=="__main__":full.main()
