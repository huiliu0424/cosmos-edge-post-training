"""Bind a verified local policy-init package without historical step metadata."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath


def file_sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for block in iter(lambda:f.read(8*2**20),b''):h.update(block)
    return h.hexdigest()


def bind_policy_init(recipe, directory):
    root=Path(directory).resolve(strict=True)
    raw=(root/'manifest.json').read_bytes()
    manifest=json.loads(raw)
    if manifest.get('format')!='pytorch_distributed_checkpoint' or manifest.get('variant')!='policy-init':
        raise ValueError('Expected a released policy-init model manifest')
    inventory=manifest.get('files',[])
    expected={'model/.metadata'}|{f'model/__{i}_0.distcp'for i in range(8)}
    if len(inventory)!=len(expected)or{row['path']for row in inventory}!=expected:
        raise ValueError('Policy-init must contain metadata and eight model shards')
    for row in inventory:
        name=PurePosixPath(row['path'])
        if name.is_absolute()or'..'in name.parts:raise ValueError('Unsafe model member path')
        f=root/row['path']
        if f.is_symlink()or f.resolve()!=f or not f.is_file()or f.stat().st_size!=row['size']or file_sha(f)!=row['sha256']:
            raise ValueError('Policy-init file verification failed: '+row['path'])
    regular=manifest.get('regular_key_count')
    if isinstance(regular,bool)or not isinstance(regular,int)or regular<=0:
        raise ValueError('Policy-init regular tensor count is missing')
    metadata=next(row for row in inventory if row['path']=='model/.metadata')
    model=str(root/'model')
    result=copy.deepcopy(recipe)
    for role in ('actor','rollout'):
        result[role]['model']['model_path']=model
        result[role]['model']['cosmos3']['initializer']=None
    gate=result['runner']['fresh_initialization_gate']
    for key in ('initial_state_dict_step','initial_state_dict_dcp_manifest_sha256',
                'initial_state_dict_eval_uri','initial_state_dict_eval_manifest_sha256'):
        gate.pop(key,None)
    gate.update(loader='cosmos3_dcp',initial_state_dict_path=model,
        initial_state_dict_metadata_sha256=metadata['sha256'],initial_state_dict_dcp_shards=8,
        initial_state_dict_key_count=regular,expected_model_key_count=regular,
        initial_state_dict_manifest_sha256=hashlib.sha256(raw).hexdigest())
    checkpoint_contract=result['runner'].setdefault('task2_fd10000_imagined_checkpoint_contract',{})
    checkpoint_contract.update(policy_initializer_uri=model,
        policy_initializer_manifest_sha256=hashlib.sha256(raw).hexdigest())
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    if a.config.stat().st_mode&0o077:raise ValueError('Private config must have mode 0600')
    c=json.loads(a.config.read_text());out=Path(c['output'])
    if out.exists():raise FileExistsError(out)
    value=bind_policy_init(json.loads(Path(c['recipe']).read_text()),c['policy_init'])
    os.umask(0o077);out.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    with out.open('x')as f:json.dump(value,f,indent=2);f.write('\n')
    print('Policy-init files verified and local actor/rollout identities bound.')


if __name__=='__main__':main()
