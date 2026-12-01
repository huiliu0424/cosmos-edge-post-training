import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from tools.download_assets import extract_verified, relative_file, sha256, verify_package


def make_archive(root, members, indexed=None):
    rows=[]
    with tarfile.open(root/'data.tar', 'w') as stream:
        for name, data in members:
            entry=tarfile.TarInfo(name);entry.size=len(data)
            stream.addfile(entry,io.BytesIO(data))
            rows.append(dict(path=name,size=len(data),sha256=hashlib.sha256(data).hexdigest()))
    (root/'content.json').write_text(json.dumps({'files':rows if indexed is None else indexed}))
    return dict(archives=['data.tar'],content_manifest='content.json')


def test_extract_checks_content_and_rejects_tampering(tmp_path):
    manifest=make_archive(tmp_path,[('meta/tasks.jsonl',b'hello')])
    extract_verified(tmp_path,manifest)
    assert (tmp_path/'meta/tasks.jsonl').read_bytes()==b'hello'
    rows=json.loads((tmp_path/'content.json').read_text());rows['files'][0]['sha256']='0'*64
    (tmp_path/'content.json').write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='hash mismatch'):
        extract_verified(tmp_path,manifest)


@pytest.mark.parametrize('name',['../escape','/absolute','nested/../../escape'])
def test_extract_rejects_traversal(tmp_path,name):
    manifest=make_archive(tmp_path,[(name,b'bad')])
    with pytest.raises(ValueError,match='Unsafe asset path'):
        extract_verified(tmp_path,manifest)


def test_extract_rejects_symlink_parent_and_missing_members(tmp_path):
    outside=tmp_path/'outside';outside.mkdir()
    root=tmp_path/'root';root.mkdir();(root/'linked').symlink_to(outside,target_is_directory=True)
    with pytest.raises(ValueError,match='escapes'):
        relative_file(root,'linked/file')
    manifest=make_archive(root,[],[dict(path='absent',size=1,sha256='0'*64)])
    with pytest.raises(ValueError,match='incomplete'):
        extract_verified(root,manifest)


def test_manifest_pin_precedes_file_trust(tmp_path):
    (tmp_path/'payload').write_bytes(b'ok')
    (tmp_path/'manifest.json').write_text(json.dumps({'files':[dict(path='payload',size=2,sha256=sha256(tmp_path/'payload'))]}))
    record={'manifest_sha256':sha256(tmp_path/'manifest.json')}
    verify_package(tmp_path,record)
    (tmp_path/'payload').write_bytes(b'no')
    with pytest.raises(ValueError,match='verification failed'):
        verify_package(tmp_path,record)
    with pytest.raises(ValueError,match='pinned release'):
        verify_package(tmp_path,{'manifest_sha256':'0'*64})
