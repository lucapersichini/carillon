"""pi started by `pi/run_pi.py` as a user would, driven through its RPC lines (`--mode rpc`) or its screen in a terminal
without a window (Windows, `win_terminal.py`): for `test_pi.py`, `check_pi_long.py` and `check_screen.py`."""

import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent


def messages(shown):
    """The text of the screen `/ring` shows over RPC: its messages, of what `Pi.command` gave back."""
    return "\n".join(e["message"] for e in shown if e.get("method") == "notify")


def lists(shown):
    """The lists asked in what `Pi.command` gave back."""
    return [e for e in shown if e.get("method") == "select"]


def answering(*answers):
    """For `Pi.command`: answers the lists in turn with these, then closes the screen."""
    left = list(answers)
    return lambda request: left.pop(0) if left else "Close"


def english(number):
    """A whole number as the screen writes it."""
    return f"{number:,}"


class Pi:
    """One run of pi over its RPC lines."""

    def __init__(self, home, url, folder, sessions=("--no-session",), launcher=()):
        """`home`: where pi is installed; `url`: the interface; `folder`: pi's working folder; `launcher`: more arguments of
        `pi/run_pi.py` (before the `--`)."""
        self.process = subprocess.Popen([sys.executable, str(HERE / "pi" / "run_pi.py"), "--pi", str(home), "--url", url, *launcher, "--",
                                         "--mode", "rpc", *sessions],
                                        cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
        self.lines = queue.Queue()
        threading.Thread(target=lambda: [self.lines.put(line) for line in self.process.stdout], daemon=True).start()
        self.count = 0

    def send(self, item):
        self.process.stdin.write(json.dumps(item) + "\n")
        self.process.stdin.flush()

    def turn(self, message, answer=None, seconds=120):
        """Sends a message and answers what is asked with `answer`: the questions asked and the events."""
        self.count += 1
        self.send({"id": str(self.count), "type": "prompt", "message": message})
        asked, events, deadline = [], [], time.time() + seconds
        while time.time() < deadline:
            try:
                line = self.lines.get(timeout=1)
            except queue.Empty:
                if self.process.poll() is not None:
                    break
                continue
            try:
                event = json.loads(line)
            except ValueError:
                events.append({"type": "text", "text": line})
                continue
            events.append(event)
            if event.get("type") == "extension_ui_request" and event.get("method") == "select":
                asked.append(event)
                self.send({"type": "extension_ui_response", "id": event["id"], "value": answer})
            if event.get("type") == "agent_settled":
                return asked, events
        raise AssertionError("pi did not finish the turn:\n" + "".join(json.dumps(e)[:300] + "\n" for e in events[-15:]))

    def command(self, message, answer, seconds=60):
        """Runs an extension's command (`/name`), answering each list it shows with `answer(request)`: what it asked of
        the interface, in order, until pi says it has handled the command."""
        self.count += 1
        self.send({"id": str(self.count), "type": "prompt", "message": message})
        shown, deadline = [], time.time() + seconds
        while time.time() < deadline:
            try:
                line = self.lines.get(timeout=1)
            except queue.Empty:
                if self.process.poll() is not None:
                    break
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "extension_ui_request":
                shown.append(event)
                if event.get("method") == "select":
                    self.send({"type": "extension_ui_response", "id": event["id"], "value": answer(event)})
            if event.get("type") == "response" and event.get("id") == str(self.count):
                return shown
        raise AssertionError("pi did not handle the command:\n" + "".join(json.dumps(e)[:600] + "\n" for e in shown[-6:]))

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.process.stdout.close()


class Screen:
    """One run of pi in a terminal, as a user has it (Windows)."""

    def __init__(self, home, url, folder, sessions=("--no-session",), launcher=()):
        from win_terminal import Terminal

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        self.terminal = Terminal([sys.executable, str(HERE / "pi" / "run_pi.py"), "--pi", str(home), "--url", url, *launcher, "--", *sessions],
                                 folder, env)
        self.wait = self.terminal.wait
        self.type = self.terminal.type
        self.shown = self.terminal.shown
        self.wait("ring_screen.ts")

    def open(self):
        """Types `/ring` and waits for the screen."""
        from win_terminal import ENTER

        self.type("/ring")
        self.wait("Ring: state, measurements and administration")
        self.type(ENTER)
        return self.wait("Ring - administration")

    def choose(self, option, first="No"):
        """In a list showing, whose preselected line is `first`: moves down to `option` and takes it."""
        from win_terminal import DOWN, ENTER

        def marked():
            return [line for line in self.shown().splitlines() if "→ " in line]

        self.wait(f"→ {first}")
        for _ in range(8):
            if f"→ {option}" in self.shown():
                break
            before, deadline = marked(), time.time() + 5
            self.type(DOWN)
            while marked() == before and time.time() < deadline:
                time.sleep(0.05)
        self.wait(f"→ {option}")
        self.type(ENTER)

    def gone(self, text, seconds=60):
        """Waits until the screen no longer shows `text`."""
        deadline = time.time() + seconds
        while text in self.shown():
            if time.time() > deadline:
                raise AssertionError(f"the screen still shows {text!r}:\n{self.shown()}")
            time.sleep(0.05)

    def close(self):
        self.terminal.close()
