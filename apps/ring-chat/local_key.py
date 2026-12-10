"""The PC's key: what a program of this PC shows the ring's conversation port, and what the interface asks of the
programs that use it (roadmap R1).

One key a user's account on a PC, 64 hexadecimal digits in a file that only the account reads: made by whichever of
our programs starts first (the supervisor, the first node, this interface), read by the others, and never sent to
another PC; it is not the ring's secret. It keeps out the programs of other accounts of the PC and any program that
only knows the port. It does not keep out a program that runs as the same account: that one can read the file too.

Where it is: `%LOCALAPPDATA%\\mesh-moe\\local-key` on Windows, `$XDG_DATA_HOME/mesh-moe/local-key` (else
`~/.local/share/mesh-moe/local-key`) elsewhere; `--key-file FILE` of a program says another. This is the same file and
the same format as `mesh_peer::ring_access::local_key`.
"""

import os
import pathlib
import re
import secrets
import sys
import time

# what a port with the key says to a connection that did not offer it first, and to a wrong one (as the node program
# and the supervisor say it): words a caller recognises
NEEDS = "this port takes the PC's key first"
WRONG = "this is not the PC's key"
_KEY = re.compile(r"[0-9a-fA-F]{64}")


def default_file():
    """Where this account's programs keep the key unless told otherwise, or None where the system names no folder."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
    else:
        home = os.environ.get("HOME")
        base = os.environ.get("XDG_DATA_HOME") or (os.path.join(home, ".local", "share") if home else None)
    return pathlib.Path(base) / "mesh-moe" / "local-key" if base else None


def _valid(text, file):
    text = text.strip()
    if not _KEY.fullmatch(text):
        raise ValueError(f"{file} does not hold the PC's key (64 hexadecimal digits); delete it to have another made")
    return text.lower()


def _read(file):
    # a program that has just made it may not have it all there for a moment
    for _ in range(40):
        text = pathlib.Path(file).read_text(encoding="ascii", errors="replace")
        if text.strip():
            return _valid(text, file)
        time.sleep(0.05)
    return _valid("", file)


def load(file=None, make=True):
    """The key in `file` (the default one if none is given). With `make`, a key is made there when there is none (32
    random bytes, readable by its owner alone where the system has such rights: Unix; on Windows the file takes the rights
    of its folder, which for the default is the account's own), written beside and linked into place so that programs
    starting at once end with one key. Without `make`, None when there is no file. ValueError: no folder is known, or the
    file holds no key (it is never replaced)."""
    file = pathlib.Path(file) if file is not None else default_file()
    if file is None:
        raise ValueError("no folder for the PC's key is known on this system: --key-file FILE")
    if file.exists():
        return _read(file)
    if not make:
        return None
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    made = secrets.token_hex(32)
    beside = file.with_name(f"{file.name}.{made[:12]}.new")
    descriptor = os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as out:
            out.write(made)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(beside, file)
        except FileExistsError:
            return _read(file)
        return made
    finally:
        try:
            os.unlink(beside)
        except OSError:
            pass
