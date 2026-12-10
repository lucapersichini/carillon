"""Builds the coding agent's bundle: one folder to carry (a USB stick, a share) to a Windows PC and install there in one
step, with no network and nothing else installed (roadmap R4, R8).

    python build_bundle.py --out OUT_FOLDER --programs RELEASE_FOLDER --pi-home PI_FOLDER --model MODEL_FOLDER --node NODE_EXE [--cache DIR] [--zip]

- RELEASE_FOLDER holds the three programs built with `cargo build --release -p mesh-peer --features real-model --example
  qwen-ring-supervisor --example qwen-ring-node --example qwen-ring-setup` (target/release/examples).
- PI_FOLDER is where pi was installed (README: `npm ci --ignore-scripts` from pi/package.json and pi/package-lock.json).
- MODEL_FOLDER holds tokenizer.json and chat_template.jinja.
- NODE_EXE is the node.exe of a Node.js installation (the version in inputs.json, signed by its publisher).

What comes from outside the repository is pinned in `inputs.json`: a Python that embeds, three wheels (by SHA-256 from PyPI),
the node.exe (version and publisher's signature checked) and pi (its lock file must be this repository's). Nothing is
fetched at install time. The bundle holds `MANIFEST.sha256`, the SHA-256 of every file in it: the installer checks the
carried folder against it (that finds a damaged copy, it does not stop a person who changes the folder AND the manifest).
It does not hold the ring's join file (it carries the ring's secret): that is given at install time.
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
RING_CHAT = HERE.parent
REPO = RING_CHAT.parent.parent
# what ring_chat.py needs to run, and what pi's launcher needs beside it
RUNTIME = ("ring_chat.py", "slots.py", "conversation.py", "ring_link.py", "ring_meter.py", "qwen_format.py", "sampling.py",
           "loop_brake.py", "local_key.py", "talk_saves.py")
PI_FILES = ("run_pi.py", "approve.ts", "ring_screen.ts", "package.json", "package-lock.json")
SCRIPTS = ("install.cmd", "install.ps1", "agent.ps1", "uninstall.ps1")
PROGRAMS = ("qwen-ring-supervisor.exe", "qwen-ring-node.exe", "qwen-ring-setup.exe")
MODEL_FILES = ("tokenizer.json", "chat_template.jinja")


def digest(path):
    found = hashlib.sha256()
    with open(path, "rb") as source:
        for piece in iter(lambda: source.read(1 << 20), b""):
            found.update(piece)
    return found.hexdigest()


def powershell(text):
    done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", text], capture_output=True, text=True, timeout=120)
    return done.stdout.strip()


def require_signed(path, signer):
    """The program carries a valid Authenticode signature of `signer`."""
    said = powershell(f"$s = Get-AuthenticodeSignature -LiteralPath '{path}'; \"$($s.Status)|$($s.SignerCertificate.Subject)\"")
    status, _, subject = said.partition("|")
    if status != "Valid" or signer not in subject:
        raise SystemExit(f"{path}: expected a valid signature of {signer}, found {said!r}")


def fetch(url, expected, cache):
    """The file at `url`, kept in `cache`, whose SHA-256 is `expected` (None: it is only reported)."""
    target = cache / url.rsplit("/", 1)[1]
    if not target.exists():
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as answer, open(target, "wb") as out:
            shutil.copyfileobj(answer, out)
    found = digest(target)
    if expected is None:
        print(f"  {target.name}: sha256 {found} (not pinned yet: put it in inputs.json)")
    elif found != expected:
        raise SystemExit(f"{target.name}: sha256 {found}, inputs.json says {expected}")
    return target


def commit():
    """The commit the sources are from, and whether the files this bundle is made of have changes not committed."""
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    changed = subprocess.run(["git", "status", "--porcelain", "--", "apps/ring-chat", "apps/mesh-peer", "crates"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return head or "unknown", bool(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="where the bundle folder `mesh-moe-agent` is made (not there yet)")
    parser.add_argument("--programs", required=True)
    parser.add_argument("--pi-home", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--cache", help="where the downloads are kept (default: OUT/cache)")
    parser.add_argument("--zip", action="store_true", help="also make OUT/mesh-moe-agent-COMMIT.zip")
    a = parser.parse_args()
    pins = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    out = pathlib.Path(a.out).resolve()
    bundle = out / "mesh-moe-agent"
    if bundle.exists():
        raise SystemExit(f"{bundle} is there already: remove it first")
    cache = pathlib.Path(a.cache).resolve() if a.cache else out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    # the programs
    programs = pathlib.Path(a.programs)
    (bundle / "bin").mkdir(parents=True)
    for name in PROGRAMS:
        if not (programs / name).is_file():
            raise SystemExit(f"{programs / name} is not there: build it first (see --help)")
        shutil.copy2(programs / name, bundle / "bin" / name)

    # Python that embeds, with the three wheels unpacked into it
    python = pins["python"]
    zipped = fetch(python["url"], python["sha256"], cache)
    (bundle / "python").mkdir()
    with zipfile.ZipFile(zipped) as source:
        source.extractall(bundle / "python")
    require_signed(bundle / "python" / "python.exe", python["signer"])
    site = bundle / "python" / "Lib" / "site-packages"
    site.mkdir(parents=True)
    for wheel in pins["wheels"]:
        with zipfile.ZipFile(fetch(wheel["url"], wheel["sha256"], cache)) as source:
            source.extractall(site)
    stem = next((bundle / "python").glob("python3*._pth"))
    # the interface's sources and the packages, and `site` (the embedded Python imports neither the folder of the script nor pip's places)
    stem.write_text("\n".join([stem.name.replace("._pth", ".zip"), ".", "..\\ring-chat", "Lib\\site-packages", "import site", ""]), encoding="ascii")

    # Node.js and pi
    node = pathlib.Path(a.node)
    found = subprocess.run([str(node), "--version"], capture_output=True, text=True).stdout.strip()
    if found != f"v{pins['node']['version']}":
        raise SystemExit(f"{node} is {found}, inputs.json says v{pins['node']['version']}")
    require_signed(node, pins["node"]["signer"])
    (bundle / "node").mkdir()
    shutil.copy2(node, bundle / "node" / "node.exe")
    pi_home = pathlib.Path(a.pi_home)
    # (the repository's copy may have Windows line ends from the checkout)
    if (pi_home / "package-lock.json").read_bytes().replace(b"\r\n", b"\n") != (RING_CHAT / "pi" / "package-lock.json").read_bytes().replace(b"\r\n", b"\n"):
        raise SystemExit(f"{pi_home / 'package-lock.json'} is not pi/package-lock.json of this repository")
    (bundle / "pi").mkdir()
    shutil.copytree(pi_home / "node_modules", bundle / "pi" / "node_modules", symlinks=False)

    # the interface, pi's launcher and screens, the model's tokenizer
    (bundle / "ring-chat" / "pi").mkdir(parents=True)
    for name in RUNTIME:
        shutil.copy2(RING_CHAT / name, bundle / "ring-chat" / name)
    for name in PI_FILES:
        shutil.copy2(RING_CHAT / "pi" / name, bundle / "ring-chat" / "pi" / name)
    (bundle / "model").mkdir()
    for name in MODEL_FILES:
        shutil.copy2(pathlib.Path(a.model) / name, bundle / "model" / name)
    for name in SCRIPTS:
        shutil.copy2(HERE / name, bundle / name)

    head, changed = commit()
    (bundle / "VERSION.txt").write_text(
        f"mesh-moe coding agent\nsources: commit {head}{' + changes not committed' if changed else ''}\nbuilt: {time.strftime('%Y-%m-%d')}\n", encoding="utf-8")
    lines = ["Components of this bundle (what comes from outside the repository is pinned in agent/inputs.json):", ""]
    lines += [f"Python (embeddable) {python['version']}  {python['license']}  signed by {python['signer']}"]
    lines += [f"{w['name']} {w['version']}  {w['license']}  {w['file']}  sha256 {w['sha256']}" for w in pins["wheels"]]
    lines += [f"Node.js {pins['node']['version']}  {pins['node']['license']}  signed by {pins['node']['signer']}",
              f"pi {pins['pi']['version']} (@earendil-works/pi-coding-agent) and its dependencies  {pins['pi']['license']} (each with its own license file in pi/node_modules)",
              f"model files  {pins['model_files']['license']}", ""]
    lines += [f"model/{n}  sha256 {digest(bundle / 'model' / n)}" for n in MODEL_FILES]
    (bundle / "THIRD-PARTY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # the manifest: every file, last
    files = sorted(p for p in bundle.rglob("*") if p.is_file())
    (bundle / "MANIFEST.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(bundle).as_posix()}\n" for p in files), encoding="utf-8")
    size = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())
    print(f"bundle: {bundle}\n  {len(files) + 1} files, {size / 1e6:.0f} MB; sources commit {head}{' + changes not committed' if changed else ''}")
    if a.zip:
        archive = out / f"mesh-moe-agent-{head}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as target:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    target.write(path, path.relative_to(out).as_posix())
        print(f"  zip: {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    sys.exit(main())
