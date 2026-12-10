"""Starts pi, a terminal coding agent, on the Qwen ring through `ring_chat.py`.

Run it FROM THE FOLDER THE AGENT SHOULD WORK IN:

    python run_pi.py --pi PI_FOLDER [--url http://127.0.0.1:8080/v1] [-- more of pi's own arguments]

PI_FOLDER is where pi was installed from this folder's package.json and package-lock.json:

    copy package.json package-lock.json into PI_FOLDER, then there:  npm ci --ignore-scripts

pi starts with the approval gate (`approve.ts`) and the ring's administration screen (`/ring`, `ring_screen.ts`),
offline (it would otherwise fetch other programs and newer versions), with four tools, with nothing taken from the
working folder but its instruction files, and with its settings and sessions under PI_FOLDER/agent.
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import local_key  # noqa: E402  (the interface's folder)

MODEL = "qwen3.6-35b-a3b"


def write_json(path, values):
    """Sets these entries of a JSON file, keeping what else it holds."""
    held = {}
    if path.exists():
        held = json.loads(path.read_text(encoding="utf-8"))
    # put in place whole: another start of pi may be reading it
    partial = path.with_name(f"{path.name}.{os.getpid()}")
    partial.write_text(json.dumps({**held, **values}, indent=2) + "\n", encoding="utf-8")
    for attempt in range(40):
        try:
            return os.replace(partial, path)
        except PermissionError:
            # Windows: the file is open for a moment elsewhere
            if attempt == 39:
                raise
            time.sleep(0.05)


def configure(folder, url, context, answer):
    folder.mkdir(parents=True, exist_ok=True)
    model = {"id": MODEL, "name": "Qwen3.6 on the ring", "reasoning": True, "input": ["text"], "contextWindow": context, "maxTokens": answer,
             "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
    compat = {"supportsDeveloperRole": False, "supportsReasoningEffort": False, "supportsStore": False, "maxTokensField": "max_tokens",
              "thinkingFormat": "qwen-chat-template"}
    write_json(folder / "models.json", {"providers": {"ring": {"baseUrl": url, "api": "openai-completions", "apiKey": "$RING_PI_KEY",
                                                               "compat": compat, "models": [model]}}})
    write_json(folder / "settings.json", {"defaultProvider": "ring", "defaultModel": MODEL, "enabledModels": [f"ring/{MODEL}"],
                                          "enableAnalytics": False, "defaultProjectTrust": "never"})


def environment(folder, url, key=None):
    # no other model's key reaches pi, so that what is typed here cannot go to a service outside
    env = {k: v for k, v in os.environ.items() if not k.upper().endswith(("_API_KEY", "_OAUTH_TOKEN"))}
    env["PI_OFFLINE"] = "1"
    env["PI_CODING_AGENT_DIR"] = str(folder)
    # the key the interface asks of its callers: the one named in RING_CHAT_KEY, else the PC's (`local_key.py`)
    env["RING_PI_KEY"] = os.environ.get("RING_CHAT_KEY") or key or "none"
    # for the administration screen (`ring_screen.ts`)
    env["RING_PI_URL"] = url
    return env


def command(node, entry, extra):
    # the screen before the gate: it closes itself before the gate asks anything
    return [node, str(entry), "--offline", "--no-approve", "--no-extensions", "--extension", str(HERE / "ring_screen.ts"),
            "--extension", str(HERE / "approve.ts"), "--no-mcp",
            "--no-skills", "--no-prompt-templates", "--tools", "read,bash,edit,write", "--provider", "ring", "--model", MODEL,
            # the terminal's own scrollback holds all of what is asked to approve
            "--tui-mode", "regular", *extra]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pi", default=os.environ.get("RING_PI_HOME"), help="where pi is installed (or the variable RING_PI_HOME)")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1", help="where ring_chat.py listens (this PC only)")
    parser.add_argument("--context", type=int, default=262144, help="as ring_chat.py's --context (default %(default)s)")
    parser.add_argument("--max-tokens", type=int, help="the longest answer pi asks for; unless given, the context (pi itself asks for no more than the room its "
                                                       "conversation leaves): an answer ends where the model ends it")
    parser.add_argument("--key-file", metavar="FILE", help="the PC's key, as ring_chat.py's --key-file (this account's own file unless given; made if there is none)")
    a = parser.parse_args(argv)
    if not a.pi:
        parser.error("say where pi is installed: --pi PI_FOLDER")
    if urllib.parse.urlsplit(a.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        parser.error("--url is on this PC (from another PC, forward the port through an encrypted tunnel)")
    home = pathlib.Path(a.pi).resolve()
    entry = home / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"
    node = shutil.which("node")
    if node is None or not entry.is_file():
        parser.error("Node.js was not found" if node is None else f"pi is not installed in {home}")
    try:
        key = local_key.load(a.key_file)
    except (ValueError, OSError) as why:
        parser.error(str(why))
    configure(home / "agent", a.url, a.context, a.max_tokens or a.context)
    try:
        return subprocess.call(command(node, entry, extra), env=environment(home / "agent", a.url, key))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
