"""Tests of pi on the interface and the stand-in ring: what needs approval is not done without it, pi's later turns
read only what is new, and the screen `/ring` shows the ring and does only what is confirmed. pi runs for real,
driven through its `--mode rpc` and, on Windows, in a terminal without a window (`win_terminal.py`) with keys typed
as a user would.

    set RING_CHAT_MODEL (as for test_ring_chat.py) and RING_PI_HOME (where pi is installed), then
    python -m unittest test_pi -v
"""

import json
import os
import pathlib
import random
import re
import string
import sys
import tempfile
import threading
import unittest

from conversation import MOST_CONTEXT, Conversation
from fake_ring import FakeRing, a_pc, a_stats
from pi_driver import Pi as Driver, Screen, answering, english, lists, messages
from qwen_format import QwenFormat
from ring_chat import Interface
from ring_link import RingLink
from talk_saves import TalkSaves
from win_terminal import ENTER, ESCAPE

FOLDER, PI = os.environ.get("RING_CHAT_MODEL"), os.environ.get("RING_PI_HOME")


def ask(tool, arguments):
    """What makes the stand-in ring answer with this tool call."""
    return f"[[tool {tool} {json.dumps(arguments)}]]"


class Pi(Driver):
    """One run of pi over its RPC lines, from the pi installed in RING_PI_HOME."""

    def __init__(self, url, folder, sessions=("--no-session",)):
        super().__init__(PI, url, folder, sessions)


def results(events):
    """The results the tools gave, as pi reported them."""
    return [json.dumps(e.get("result")) + str(e.get("isError")) for e in events if e.get("type") == "tool_execution_end"]


class OnTheRing:
    """The stand-in ring, the interface on it and pi on the interface, started for each test."""

    # the context of the interface (pi is told the longest one)
    context = MOST_CONTEXT
    # whether the interface saves the conversations, as with --save-talks (here only when asked)
    saving = False

    def setUp(self):
        self.fmt = QwenFormat(FOLDER)
        self.ring = FakeRing(self.fmt).start()
        self.log = []
        self.saved = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.saves = TalkSaves(self.saved.name, "m") if self.saving else None
        self.talk = Conversation(RingLink(self.ring.address), self.fmt, context=self.context, log=self.log.append,
                                 saves=self.saves, save_every=100000, worth=64)
        self.interface = Interface("127.0.0.1:0", self.talk)
        # the interface's own lines, one a request
        import ring_chat
        self.kept_log, ring_chat.log = ring_chat.log, self.log.append
        threading.Thread(target=self.interface.serve_forever, daemon=True).start()
        self.work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.outside = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.folder = pathlib.Path(self.work.name)
        (self.folder / "inside.txt").write_text("inside text\n", encoding="utf-8")
        (pathlib.Path(self.outside.name) / "outside.txt").write_text("outside text\n", encoding="utf-8")
        self.pi = self.start_pi(f"http://127.0.0.1:{self.interface.server_address[1]}/v1")

    def start_pi(self, url):
        return Pi(url, self.folder)

    def tearDown(self):
        import ring_chat
        self.pi.close()
        self.interface.shutdown()
        self.interface.server_close()
        ring_chat.log = self.kept_log
        self.talk.ring.close()
        self.ring.close()
        if self.saves is not None:
            self.saves.close()
        self.saved.cleanup()
        self.work.cleanup()
        self.outside.cleanup()

    def requests(self):
        """(prompt tokens, already held) of the requests, from the interface's lines."""
        found = [re.match(r"prompt (\d+) tokens \((\d+) already held\)", line) for line in self.log]
        return [(int(m.group(1)), int(m.group(2))) for m in found if m]


@unittest.skipUnless(FOLDER and PI, "set RING_CHAT_MODEL and RING_PI_HOME")
class PiOnTheRing(OnTheRing, unittest.TestCase):
    def test_a_resumed_session_after_a_restart_reads_only_what_is_new(self):
        # the pi of every test is ended first: both write the address they were started with in the same settings
        self.pi.close()
        sessions, saves = tempfile.TemporaryDirectory(ignore_cleanup_errors=True), tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(sessions.cleanup)
        self.addCleanup(saves.cleanup)

        def run(extra, messages):
            """A run of the interface with `--save-talks` and a run of pi on it, both ended."""
            kept = TalkSaves(saves.name, "m")
            talk = Conversation(RingLink(self.ring.address), self.fmt, log=self.log.append, saves=kept, save_every=100000, worth=64)
            interface = Interface("127.0.0.1:0", talk)
            threading.Thread(target=interface.serve_forever, daemon=True).start()
            pi = Pi(f"http://127.0.0.1:{interface.server_address[1]}/v1", self.folder, ("--session-dir", sessions.name, *extra))
            try:
                for message in messages:
                    pi.turn(message, answer="Yes, do it")
            finally:
                pi.close()
                interface.shutdown()
                interface.stop()
                interface.server_close()
                talk.ring.close()
                kept.close()

        run((), ["Hello", ask("bash", {"command": "echo ran > ran.txt"})])
        before = self.requests()
        # the nodes' memory goes, their disks stay
        self.ring.read, self.ring.pending, self.ring.queue, self.ring.marks = [], None, [], []
        run(("--continue",), ["Go on"])
        after = self.requests()[len(before):]
        print(f"\n    before the restart (prompt, already held): {before}; after it: {after}", file=sys.stderr)
        self.assertEqual(len(after), 1, self.log)
        prompt, held = after[0]
        self.assertGreater(held, before[-1][0], self.log)
        self.assertLess(prompt - held, 80, self.log)

    def test_nothing_changes_without_a_yes(self):
        made = self.folder / "made.txt"
        for tool, arguments, shown in (("write", {"path": "made.txt", "content": "written by the model"}, "written by the model"),
                                       ("bash", {"command": "echo ran > made.txt"}, "echo ran > made.txt"),
                                       ("edit", {"path": "inside.txt", "edits": [{"oldText": "inside", "newText": "changed"}]}, "changed")):
            asked, events = self.pi.turn(ask(tool, arguments), answer="No")
            self.assertEqual(len(asked), 1, (tool, events[-5:]))
            self.assertIn(shown, asked[0]["title"])
            self.assertEqual(asked[0]["options"], ["No", "Yes, do it"])
            self.assertTrue(any("did not approve" in r for r in results(events)), results(events))
        self.assertFalse(made.exists())
        self.assertEqual((self.folder / "inside.txt").read_text(encoding="utf-8"), "inside text\n")

    def test_a_yes_does_it_and_later_turns_read_only_what_is_new(self):
        asked, _ = self.pi.turn(ask("write", {"path": "made.txt", "content": "written by the model"}), answer="Yes, do it")
        self.assertEqual(len(asked), 1)
        self.assertEqual((self.folder / "made.txt").read_text(encoding="utf-8"), "written by the model")
        asked, _ = self.pi.turn(ask("bash", {"command": "echo ran > ran.txt"}), answer="Yes, do it")
        self.assertEqual(len(asked), 1)
        self.assertEqual((self.folder / "ran.txt").read_text().strip(), "ran")
        requests = self.requests()
        self.assertEqual(len(requests), 4, self.log)
        print(f"\n    pi's first request: {requests[0][0]} tokens; the next ones (prompt, already held): {requests[1:]}", file=sys.stderr)
        self.assertEqual(requests[0][1], 0)
        for (prompt, held), (before, _) in zip(requests[1:], requests):
            # all of the request before, and what the ring wrote then, was still held
            self.assertGreater(held, before, self.log)
            self.assertLess(prompt - held, 80, self.log)
        self.assertNotIn("back", [k for k, _ in self.ring.asked])

    def test_reading_inside_is_free_and_outside_asks(self):
        asked, events = self.pi.turn(ask("read", {"path": "inside.txt"}), answer="No")
        self.assertEqual(asked, [])
        self.assertTrue(any("inside text" in r for r in results(events)), results(events))
        outside = (pathlib.Path(self.outside.name) / "outside.txt").as_posix()
        asked, events = self.pi.turn(ask("read", {"path": outside}), answer="No")
        self.assertEqual(len(asked), 1)
        self.assertFalse(any("outside text" in r for r in results(events)), results(events))

    def test_a_hidden_character_is_shown(self):
        asked, _ = self.pi.turn(ask("bash", {"command": "echo safe\r\u001b[2Krm everything \u202eexe"}), answer="No")
        self.assertIn("<U+000D><U+001B>[2K", asked[0]["title"])
        self.assertIn("<U+202E>", asked[0]["title"])
        self.assertNotIn("\u001b", asked[0]["title"])

    def test_only_the_four_tools_are_offered(self):
        self.pi.turn("Hello", answer="No")
        text = self.fmt.decode(self.ring.read)
        self.assertEqual(re.findall(r'"type": "function", "function": \{"name": "([a-z_]+)"', text), ["read", "bash", "edit", "write"])
        # started without --context: pi was told the longest one, as the interface's own default
        models = json.loads((pathlib.Path(PI) / "agent" / "models.json").read_text(encoding="utf-8"))
        self.assertEqual(models["providers"]["ring"]["models"][0]["contextWindow"], MOST_CONTEXT)


@unittest.skipUnless(FOLDER and PI, "set RING_CHAT_MODEL and RING_PI_HOME")
class TheAdministrationScreen(OnTheRing, unittest.TestCase):
    """`/ring` where pi has no terminal: the same sheet as a message, the actions as a list."""

    def resets(self):
        return sum(1 for kind, _ in self.ring.asked if kind == "reset")

    def test_it_shows_the_ring_and_asks_neither_the_model_nor_the_conversation(self):
        self.pi.turn("Hello", answer="No")
        held, asked = len(self.talk.held), len(self.ring.asked)
        shown = self.pi.command("/ring", answering())
        text = messages(shown)
        self.assertIn("Ring        answers", text)
        self.assertIn(f"Context     {english(held)} of {english(MOST_CONTEXT)} tokens", text)
        self.assertIn("Last        finished", text)
        self.assertIn("Saves       off", text)
        # numbers only: neither what was asked nor what was answered
        self.assertNotIn("Hello", text)
        self.assertNotIn("This turn read", text)
        self.assertEqual(lists(shown)[0]["options"], ["Close", "Refresh", "restart the conversation"])
        self.assertEqual(len(self.requests()), 1, self.log)
        self.assertEqual(len(self.ring.asked), asked, self.ring.asked[asked:])

    def test_a_restart_is_asked_first_and_no_does_nothing(self):
        self.pi.turn("Hello", answer="No")
        held, resets = len(self.talk.held), self.resets()
        shown = self.pi.command("/ring", answering("restart the conversation", "No"))
        question = lists(shown)[1]
        self.assertEqual(question["options"], ["No", "Yes, restart"])
        self.assertIn("Restart the ring's conversation?", question["title"])
        self.assertIn("Nothing was done.", messages(shown))
        self.assertEqual((len(self.talk.held), self.resets()), (held, resets))
        shown = self.pi.command("/ring", answering("restart the conversation", "Yes, restart"))
        self.assertIn(f"Done: the ring forgot {english(held)} tokens.", messages(shown))
        self.assertIn("Context     0 of", messages(shown))
        self.assertEqual((self.ring.read, self.resets()), ([], resets + 1))
        # nothing more to forget
        self.assertEqual(lists(shown)[-1]["options"], ["Close", "Refresh"])

    def test_it_says_when_the_interface_is_gone(self):
        self.interface.shutdown()
        self.interface.server_close()
        shown = self.pi.command("/ring", answering())
        self.assertIn("ring_chat does not answer", messages(shown))
        self.assertEqual(lists(shown)[0]["options"], ["Close", "Refresh"])


@unittest.skipUnless(FOLDER and PI, "set RING_CHAT_MODEL and RING_PI_HOME")
class TheScreenBehindASupervisor(OnTheRing, unittest.TestCase):
    """The same screen where a supervisor forms the ring: what it says of the ring and of the PCs."""

    saving = True

    def setUp(self):
        super().setUp()
        pcs = [a_pc("pc-a", 0, here=True, stats=a_stats()), a_pc("pc-b", 1, node="loading", should_hold=range(10), stats=a_stats(memory_mb=1812, links_resent=30)), a_pc("pc-c", None, heard=False, unheard_s=200)]
        self.ring.supervise(pcs)

    def test_the_ring_its_pcs_and_no_action_while_one_is_formed(self):
        self.pi.turn("Hello", answer="No")
        text = messages(self.pi.command("/ring", answering()))
        self.assertIn("Ring        ready: ring no. 1 of 2 nodes", text)
        self.assertIn("PCs         2 heard of 3 listed; pc-a decides", text)
        self.assertIn("pc-a (this PC): place 0, ready, 8 files", text)
        self.assertIn("place 1, loading its part, 8 files, 2 missing", text)
        self.assertIn("pc-c: outside the ring, not heard for 3 min 20 s", text)
        self.assertNotIn("Hello", text)
        # what the nodes say of themselves (roadmap R4.2): on the PC's line, and the ring's in a few lines
        self.assertIn("pc-a (this PC): place 0, ready, 8 files, memory 1,709 MB, messages sent 51,234, resent 12", text)
        self.assertIn("Nodes       2 of 2 have said their state", text)
        self.assertIn("memory from 1,709 to 1,812 MB (most: pc-b)", text)
        self.assertIn("messages sent 102,468, resent 42 (0.04% of those sent); most: pc-b (30)", text)
        self.assertIn("drafts: the model read 980 and took 700 (71.4%)", text)
        self.assertNotIn("does not say them", text)
        # the question before the saves are deleted says what stays on other PCs
        shown = self.pi.command("/ring", answering("save now", "Yes, save", "delete the saves", "No"))
        self.assertIn("the files on PCs outside this ring", lists(shown)[3]["title"])
        self.ring.new_ring("starting", "the ring is starting")
        # the interface asks again after a while
        self.interface.seen = None
        shown = self.pi.command("/ring", answering())
        self.assertIn("Ring        being formed (ring no. 2 of 2 nodes): a request waits", messages(shown))
        self.assertIn("Context     not known", messages(shown))
        self.assertEqual(lists(shown)[0]["options"], ["Close", "Refresh"])


    def test_this_pc_joins_the_ring_and_leaves_it_only_after_a_yes(self):
        """A PC that only asks can enter the ring from the agent, and one that has a place can leave it (R4); the supervisor does it."""
        self.ring.supervise([a_pc("pc-a", None, here=True, guest=True), a_pc("pc-b", 0), a_pc("pc-c", 1)], forwards=True, guest=True)
        self.interface.seen = None
        text = messages(self.pi.command("/ring", answering()))
        self.assertIn("This PC     only asks: holds no model files and takes no place", text)
        self.assertIn("pc-a (this PC): only asks", text)
        shown = self.pi.command("/ring", answering("join the ring", "No"))
        self.assertEqual(lists(shown)[0]["options"][-1], "join the ring")
        question = lists(shown)[1]
        self.assertEqual(question["options"], ["No", "Yes, join"])
        self.assertIn("Let this PC join the ring?", question["title"])
        self.assertIn("about 11 GB", question["title"])
        self.assertIn("Nothing was done.", messages(shown))
        self.assertEqual(self.ring.roles, [])
        shown = self.pi.command("/ring", answering("join the ring", "Yes, join"))
        self.assertIn("Done: this PC joins the ring", messages(shown))
        self.assertIn("This PC     is part of the ring", messages(shown))
        self.assertEqual(self.ring.roles, ["join"])
        self.assertEqual(lists(shown)[-1]["options"][-1], "leave the ring")
        shown = self.pi.command("/ring", answering("leave the ring", "Yes, leave"))
        self.assertIn("Let this PC leave the ring?", lists(shown)[1]["title"])
        self.assertIn("Done: this PC leaves the ring: from now on it only asks.", messages(shown))
        self.assertEqual(self.ring.roles, ["join", "leave"])
        # the supervisor's refusal is shown in its own words
        self.ring.refuse_join = "this PC has 5 GB free where the node files go; a place in the ring takes about 11 GB"
        shown = self.pi.command("/ring", answering("join the ring", "Yes, join"))
        self.assertIn("The supervisor did not do it: this PC has 5 GB free", messages(shown))
        # nothing of the conversation was asked
        self.assertEqual(self.ring.asked, [])


@unittest.skipUnless(FOLDER and PI, "set RING_CHAT_MODEL and RING_PI_HOME")
class TheAdministrationOfSavesOnTheScreen(OnTheRing, unittest.TestCase):
    saving = True

    def test_saved_now_and_deleted_only_after_a_yes(self):
        self.pi.turn("Hello", answer="No")
        held = len(self.talk.held)
        self.assertEqual(self.ring.disk, {})
        shown = self.pi.command("/ring", answering("save now", "Yes, save", "delete the saves", "No"))
        first, save, second, delete = lists(shown)[:4]
        self.assertEqual(first["options"], ["Close", "Refresh", "restart the conversation", "save now"])
        self.assertEqual(save["options"], ["No", "Yes, save"])
        self.assertEqual(second["options"][-1], "delete the saves")
        self.assertEqual(delete["options"], ["No", "Yes, delete"])
        self.assertIn("This cannot be undone", delete["title"])
        self.assertIn(f"Done: {english(held)} tokens saved", messages(shown))
        name, (read, _, _) = next(iter(self.ring.disk.items()))
        self.assertGreaterEqual(len(read), held - 1)
        self.assertEqual(len(self.saves.recorded()), 1)
        shown = self.pi.command("/ring", answering("delete the saves", "Yes, delete"))
        self.assertIn("Done: 1 save deleted.", messages(shown))
        self.assertEqual((self.ring.disk[name][0], self.saves.recorded()), ([], []))
        self.assertEqual(lists(shown)[-1]["options"], ["Close", "Refresh"])


@unittest.skipUnless(FOLDER and PI and os.name == "nt", "set RING_CHAT_MODEL and RING_PI_HOME; Windows only (ConPTY)")
class TheScreenInPisTerminal(OnTheRing, unittest.TestCase):
    """`/ring` as a user has it: pi in a terminal, keys typed."""

    saving = True

    def start_pi(self, url):
        return Screen(PI, url, self.folder)

    def say(self, message):
        self.pi.type(message)
        self.pi.type(ENTER)

    def test_the_keys_ask_first_and_do_only_after_a_yes(self):
        screen = self.pi
        self.say("Hello")
        screen.wait("This turn read")
        screen.open()
        screen.wait("r restart the conversation   s save now")
        self.assertIn("Ring        answers", screen.shown())
        held = len(self.talk.held)
        # a hurried Enter answers No
        screen.type("r")
        screen.wait("→ No")
        screen.type(ENTER)
        screen.wait("Nothing was done.")
        self.assertEqual(len(self.talk.held), held)
        screen.wait("s save now")
        screen.type("s")
        screen.choose("Yes, save")
        screen.wait(f"Done: {english(held)} tokens saved")
        screen.wait("c delete the saves")
        screen.type("r")
        screen.choose("Yes, restart")
        screen.wait(f"Done: the ring forgot {english(held)} tokens.")
        screen.wait("Context     0 of")
        self.assertEqual(self.ring.read, [])
        screen.wait("c delete the saves")
        screen.type("c")
        screen.choose("Yes, delete")
        screen.wait("Done: 1 save deleted.")
        screen.wait("nothing to do now")
        self.assertEqual(self.saves.recorded(), [])
        screen.type(ESCAPE)
        screen.gone("Ring - administration")
        self.assertEqual(len(self.requests()), 1, self.log)

    def test_the_key_e_joins_the_ring_after_a_yes_and_then_offers_to_leave(self):
        self.ring.supervise([a_pc("pc-a", None, here=True, guest=True), a_pc("pc-b", 0), a_pc("pc-c", 1)], forwards=True, guest=True)
        screen = self.pi
        self.say("Hello")
        screen.wait("This turn read")
        screen.open()
        screen.wait("e join the ring")
        self.assertIn("This PC     only asks", screen.shown())
        screen.type("e")
        screen.wait("→ No")
        screen.type(ENTER)
        screen.wait("Nothing was done.")
        self.assertEqual(self.ring.roles, [])
        screen.wait("e join the ring")
        screen.type("e")
        screen.choose("Yes, join")
        screen.wait("Done: this PC joins the ring")
        screen.wait("e leave the ring")
        self.assertEqual(self.ring.roles, ["join"])
        self.assertIn("This PC     is part of the ring", screen.shown())

    def test_it_follows_a_request_at_work_and_offers_nothing_meanwhile(self):
        self.ring.delay = 0.05
        screen = self.pi
        self.say("[[long]]")
        screen.wait("word word")
        screen.open()
        first = re.search(r"writing: ([\d,]+) tokens", screen.wait(re.compile(r"writing: [\d,]+ tokens"))).group(1)
        self.assertIn("actions: when the agent and the ring are free", screen.shown())
        screen.type("r")
        # it refreshes by itself
        screen.wait(re.compile(rf"writing: (?!{re.escape(first)} )[\d,]+ tokens"))
        self.assertNotIn("Restart the ring", screen.shown())
        # and the actions come when the request is over
        screen.wait("r restart the conversation")
        self.assertIn("Last        finished", screen.shown())

    def test_the_agents_question_closes_it(self):
        self.ring.delay = 0.3
        screen = self.pi
        self.say(ask("bash", {"command": "echo ran > ran.txt"}))
        screen.wait("stand-in")
        screen.open()
        screen.wait("Run this command?")
        screen.gone("Ring - administration")
        screen.wait("→ No")
        self.ring.delay = 0.0
        screen.type(ENTER)
        screen.wait("The tool's result arrived.")
        self.assertFalse((self.folder / "ran.txt").exists())


def big_file(folder):
    """A text of about 49 KB, a little under the most pi's read tool gives back (50 KB): each read of it adds as much as a
    result can to the conversation."""
    rng = random.Random(1)
    lines, size = [], 0
    while size < 49000:
        line = " ".join("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(9))
        lines.append(line)
        size += len(line) + 1
    (folder / "big.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


class Filling(OnTheRing):
    def fill(self, turns=60):
        """Turns that each read the big file, up to the first that pi summarizes in: the turns before, the events."""
        big_file(self.folder)
        events = []
        for number in range(turns):
            _, got = self.pi.turn(ask("read", {"path": "big.txt"}), seconds=300)
            events += got
            if any(e.get("type") == "compaction_end" for e in got):
                return number + 1, events
        shown = "".join(json.dumps(e)[:200] + "\n" for e in events[-10:])
        self.fail("pi did not summarize:\n" + shown + "\n".join(self.log[-10:]))


@unittest.skipUnless(FOLDER and PI, "set RING_CHAT_MODEL and RING_PI_HOME")
class PiNearTheContextsEnd(Filling, unittest.TestCase):
    """What pi does when the conversation nears the longest context: it summarizes it before it is full, and goes on."""

    def test_pi_summarizes_before_the_longest_context_is_full(self):
        turns, events = self.fill()
        ended = [e for e in events if e.get("type") == "compaction_end"]
        self.assertEqual(len(ended), 1, ended)
        self.assertEqual(ended[0].get("reason"), "threshold", ended)
        self.assertTrue(ended[0].get("result"), ended)
        self.assertFalse(ended[0].get("errorMessage"), ended)
        prompts = [prompt for prompt, _ in self.requests()]
        print(f"\n    after {turns} reads of 49 KB: the longest request {max(prompts)} tokens of {MOST_CONTEXT}, "
              f"{len(prompts)} requests; the last ones (prompt, already held): {self.requests()[-3:]}", file=sys.stderr)
        self.assertGreater(max(prompts), MOST_CONTEXT - 40000, prompts[-6:])
        self.assertLessEqual(max(prompts), MOST_CONTEXT - 2, prompts[-6:])
        # the turn after it goes on from the summary, a conversation of its own
        before = len(prompts)
        self.pi.turn("Go on", seconds=300)
        after = self.requests()[before:]
        self.assertTrue(after and after[0][0] < MOST_CONTEXT // 2, after)


@unittest.skipUnless(FOLDER and PI, "set RING_CHAT_MODEL and RING_PI_HOME")
class PiWhereARequestDoesNotFit(Filling, unittest.TestCase):
    """The interface's context is shorter than the one pi was told, so pi's own check does not stop a request in time:
    the interface refuses it, and pi summarizes and asks again."""

    context = 70000

    def test_pi_summarizes_and_tries_again(self):
        turns, events = self.fill()
        ended = [e for e in events if e.get("type") == "compaction_end"]
        self.assertEqual(ended[0].get("reason"), "overflow", ended)
        self.assertTrue(ended[0].get("willRetry"), ended)
        self.assertFalse(ended[0].get("errorMessage"), ended)
        # the request that did not fit is asked again, and answered
        last = [e["message"] for e in events if e.get("type") == "message_end" and e["message"].get("role") == "assistant"][-1]
        self.assertEqual(last.get("stopReason"), "stop", last)
        self.assertFalse(last.get("errorMessage"), last)


if __name__ == "__main__":
    unittest.main()
