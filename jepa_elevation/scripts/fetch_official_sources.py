"""Fetch pinned Meta repositories and validate files against Git blob hashes."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]/'external'
REFS = {'ijepa': '52c1ae95d05f743e000e8f10a1f3a79b10cff048',
        'vjepa2': '204698b45b3712590f06245fbfba32d3be539812'}


def main():
    ROOT.mkdir(exist_ok=True)
    manifest_file = ROOT/'upstream_manifest.json'
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        for name, sha in REFS.items():
            if manifest[name]['commit'] != sha:
                raise RuntimeError('Existing upstream commit differs')
            for relative, digest in manifest[name]['sha256'].items():
                if hashlib.sha256((ROOT/(name+'_source')/relative).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f'Existing source changed: {name}/{relative}')
        print('Existing pinned sources verified; no download needed')
        return
    manifest = {}
    for name, sha in REFS.items():
        destination = ROOT/(name+'_source')
        if destination.exists():
            raise RuntimeError(f'Inspect existing unverified directory first: {destination}')
        api = f'https://api.github.com/repos/facebookresearch/{name}'
        tree = json.load(urllib.request.urlopen(f'{api}/git/trees/{sha}?recursive=1', timeout=45))
        archive = urllib.request.urlopen(f'{api}/tarball/{sha}', timeout=60).read()
        destination.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
            prefix = tar.getmembers()[0].name.split('/')[0]+'/'
            for member in tar.getmembers():
                if member.name.startswith(prefix):
                    member.name = member.name[len(prefix):]
                    if member.name:
                        tar.extract(member, destination, filter='data')
        verified = {}
        for entry in tree['tree']:
            if entry['type'] != 'blob':
                continue
            path = destination/entry['path']
            data = path.read_bytes()
            blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if blob != entry['sha']:
                raise RuntimeError(f'Git blob mismatch: {path}')
            verified[entry['path']] = hashlib.sha256(data).hexdigest()
        manifest[name] = {'repository': f'https://github.com/facebookresearch/{name}', 'commit': sha,
                          'verified_files': len(verified), 'sha256': verified,
                          'usage': 'direct import modules' if name == 'vjepa2' else 'read-only comparison; no imported code'}
    manifest_file.write_text(json.dumps(manifest, indent=2))
    print('Pinned official sources downloaded and verified')


if __name__ == '__main__':
    main()
