"""Render an explicit recipe from private JSON bindings; never expand worker argv."""
import argparse,json,os,re
from pathlib import Path
TOKEN=re.compile(r"\$\{([A-Z0-9_]+)\}")
def render(value,bindings):
    if isinstance(value,dict):return {k:render(v,bindings)for k,v in value.items()}
    if isinstance(value,list):return [render(v,bindings)for v in value]
    if isinstance(value,str):
        exact=TOKEN.fullmatch(value)
        if exact:
            if exact[1] not in bindings:raise ValueError("Missing binding: "+exact[1])
            return bindings[exact[1]]
        def replacement(m):
            if m[1] not in bindings:raise ValueError("Missing binding: "+m[1])
            return str(bindings[m[1]])
        return TOKEN.sub(replacement,value)
    return value
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);a=p.parse_args()
    if a.config.stat().st_mode&0o077:raise ValueError("Private config must have mode 0600")
    c=json.loads(a.config.read_text());out=Path(c["output"])
    if out.exists():raise FileExistsError(out)
    result=render(json.loads(Path(c["template"]).read_text()),c["bindings"])
    os.umask(0o077);out.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with out.open("x")as f:json.dump(result,f,indent=2);f.write("\n")
if __name__=="__main__":main()
