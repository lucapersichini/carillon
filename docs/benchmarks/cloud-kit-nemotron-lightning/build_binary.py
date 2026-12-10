"""Builds the static Linux `nemotron-ring-node` in WSL from the committed files and records the commit and the SHA-256 beside it (nemotron-ring-node.build.json, read by ring_binary.verified_hash).
Run from the repository root: python .local-lab/nemotron-lightning/build_binary.py   (the repository must be clean in crates/ and apps/)."""
import hashlib
import json
from pathlib import Path
import subprocess

base = Path('.local-lab/nemotron-lightning')


def wsl_path(path):
    """The path as WSL names it (the repository is wherever it was cloned: nothing about this PC is written here)."""
    resolved = Path(path).resolve()
    return '/mnt/' + resolved.drive.rstrip(':').lower() + '/' + '/'.join(resolved.parts[1:])


assert not subprocess.check_output(['git', 'status', '--porcelain', '--', 'crates', 'apps', 'Cargo.toml', 'Cargo.lock'], text=True).strip(), 'uncommitted changes in the crates or the apps'
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
script = wsl_path(base / 'build_binary.sh')
subprocess.run(['wsl.exe', '-d', 'Ubuntu-22.04', '-u', 'root', '--', 'bash', script], check=True)
for name in ('nemotron-ring-node', 'nemotron-ring-bundle'):
    binary = base / name
    data = binary.read_bytes()
    info = dict(commit=commit, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), target='x86_64-unknown-linux-musl',
                built_in='WSL Ubuntu-22.04 (the build tools of the project), cargo build --release --offline --target x86_64-unknown-linux-musl, the example ' + name)
    (base / (name + '.build.json')).write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
