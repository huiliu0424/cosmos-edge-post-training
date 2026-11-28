"""Download only verified published immutable model revisions."""
import argparse,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("--variant",choices=["baseline","post-12k","policy-init","policy-task1","policy-task2"],required=True);p.add_argument("--destination",type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    record=json.loads((root/"artifacts.json").read_text())["models"][a.variant]
    if not record["revision"]or not record["public"]:raise SystemExit("Model upload and public download verification are pending")
    from huggingface_hub import snapshot_download
    snapshot_download(record["repo_id"],revision=record["revision"],local_dir=a.destination)
    import hashlib
    manifest=json.loads((a.destination/"manifest.json").read_text())
    for row in manifest["files"]:
        f=a.destination/row["path"];h=hashlib.sha256()
        with f.open("rb")as s:
            for b in iter(lambda:s.read(8*2**20),b""):h.update(b)
        if f.stat().st_size!=row["size"]or h.hexdigest()!=row["sha256"]:raise ValueError("Downloaded model verification failed")
    print("Downloaded model files verified")
if __name__=="__main__":main()
