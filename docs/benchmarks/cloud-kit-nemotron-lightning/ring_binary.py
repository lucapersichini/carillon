"""The static Linux binary `nemotron-ring-node` of the ring launch: built in WSL (x86_64-musl, `build_binary.ps1`) from the repository's files into this folder with `nemotron-ring-node.build.json` (the commit it was built at and
its SHA-256). The launch refuses a binary that is not the one of the crates as they are now: no file of the crates, the apps, the lock file or the manifest changed between the build's commit and HEAD."""
import hashlib
import json
from pathlib import Path
import subprocess

base = Path('.local-lab/nemotron-lightning')


def verified_hash(name='nemotron-ring-node'):
    binary, info = base / name, json.loads((base / (name + '.build.json')).read_text())
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    assert digest == info['sha256'], 'the binary is not the one the build record names'
    changed = subprocess.run(['git', 'diff', '--quiet', info['commit'], 'HEAD', '--', 'crates', 'apps', 'Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml'])
    assert changed.returncode == 0, 'the crates or the apps changed after the commit the binary was built from: rebuild it'
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--', 'crates', 'apps', 'Cargo.toml', 'Cargo.lock'], text=True).strip(), 'uncommitted changes in the crates or the apps'
    return digest
