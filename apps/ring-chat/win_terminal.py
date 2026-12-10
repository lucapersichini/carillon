"""A terminal without a window, on Windows (ConPTY), for the tests that use pi's screen as a user would: a program runs
in it, keys are typed, and what the screen shows is read. Only what the tests need of a terminal is understood: text,
cursor moves and erasing.
"""

import ctypes
import re
import subprocess
import threading
import time
from ctypes import wintypes

ENTER, ESCAPE, UP, DOWN = "\r", "\x1b", "\x1b[A", "\x1b[B"
# a control sequence, a string sequence (title, links) ended by BEL or ESC \, a two-character one, or the start of one
SEQUENCE = re.compile(r"\x1b\[([0-?]*)[ -/]*([@-~])|\x1b[\]P_^].*?(?:\x07|\x1b\\)|\x1b[^\[\]P_^]", re.DOTALL)


class Screen:
    """The characters a terminal of `columns` by `rows` shows after what was written to it, and what scrolled away."""

    def __init__(self, columns, rows):
        self.columns, self.rows = columns, rows
        self.lines = [[" "] * columns for _ in range(rows)]
        self.above = []
        self.row = self.column = 0
        self.left = ""

    def write(self, text):
        text, self.left, at = self.left + text, "", 0
        while at < len(text):
            character = text[at]
            if character == "\x1b":
                found = SEQUENCE.match(text, at)
                if not found:
                    # not all of it yet
                    self.left = text[at:]
                    return
                if found.group(2):
                    self._control(found.group(1), found.group(2))
                at = found.end()
                continue
            if character == "\r":
                self.column = 0
            elif character == "\n":
                self._down()
            elif character == "\b":
                self.column = max(0, self.column - 1)
            elif character >= " ":
                if self.column >= self.columns:
                    self.column = 0
                    self._down()
                self.lines[self.row][self.column] = character
                self.column += 1
            at += 1

    def _down(self):
        if self.row + 1 < self.rows:
            self.row += 1
        else:
            self.above.append("".join(self.lines.pop(0)).rstrip())
            self.lines.append([" "] * self.columns)

    def _control(self, arguments, letter):
        if arguments[:1] in ("?", ">", "<", "="):
            return
        numbers = [int(n) if n.isdigit() else 0 for n in arguments.split(";")]
        first, step = numbers[0], max(1, numbers[0])
        if letter in "Hf":
            self.row = min(self.rows, step) - 1
            self.column = min(self.columns, max(1, numbers[1] if len(numbers) > 1 else 1)) - 1
        elif letter == "A":
            self.row = max(0, self.row - step)
        elif letter == "B":
            self.row = min(self.rows - 1, self.row + step)
        elif letter == "C":
            self.column = min(self.columns - 1, self.column + step)
        elif letter == "D":
            self.column = max(0, self.column - step)
        elif letter == "G":
            self.column = min(self.columns, step) - 1
        elif letter == "d":
            self.row = min(self.rows, step) - 1
        elif letter == "X":
            self._blank(self.row, self.column, self.column + step)
        elif letter == "K":
            self._blank(self.row, 0 if first else self.column, self.column + 1 if first == 1 else self.columns)
        elif letter == "J":
            if first == 0:
                self._blank(self.row, self.column, self.columns)
                for row in range(self.row + 1, self.rows):
                    self._blank(row, 0, self.columns)
            elif first == 1:
                for row in range(self.row):
                    self._blank(row, 0, self.columns)
                self._blank(self.row, 0, self.column + 1)
            else:
                for row in range(self.rows):
                    self._blank(row, 0, self.columns)

    def _blank(self, row, start, end):
        for column in range(start, min(end, self.columns)):
            self.lines[row][column] = " "

    def shown(self):
        return "\n".join("".join(line).rstrip() for line in self.lines).rstrip()


class _Coord(ctypes.Structure):
    _fields_ = [("x", wintypes.SHORT), ("y", wintypes.SHORT)]


class _Startup(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("reserved", wintypes.LPWSTR), ("desktop", wintypes.LPWSTR), ("title", wintypes.LPWSTR),
                ("x", wintypes.DWORD), ("y", wintypes.DWORD), ("width", wintypes.DWORD), ("height", wintypes.DWORD),
                ("columns", wintypes.DWORD), ("rows", wintypes.DWORD), ("fill", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("show", wintypes.WORD), ("reserved_size", wintypes.WORD), ("reserved_data", ctypes.c_void_p),
                ("input", wintypes.HANDLE), ("output", wintypes.HANDLE), ("error", wintypes.HANDLE)]


class _StartupMore(ctypes.Structure):
    _fields_ = [("startup", _Startup), ("attributes", ctypes.c_void_p)]


class _Started(ctypes.Structure):
    _fields_ = [("process", wintypes.HANDLE), ("thread", wintypes.HANDLE), ("process_id", wintypes.DWORD), ("thread_id", wintypes.DWORD)]


def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, pointer = wintypes.HANDLE, ctypes.c_void_p
    for name, result, arguments in (
        ("CreatePipe", wintypes.BOOL, [ctypes.POINTER(handle), ctypes.POINTER(handle), pointer, wintypes.DWORD]),
        ("CreatePseudoConsole", ctypes.HRESULT, [_Coord, handle, handle, wintypes.DWORD, ctypes.POINTER(handle)]),
        ("ClosePseudoConsole", None, [handle]),
        ("InitializeProcThreadAttributeList", wintypes.BOOL, [pointer, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t)]),
        ("UpdateProcThreadAttribute", wintypes.BOOL, [pointer, wintypes.DWORD, ctypes.c_size_t, pointer, ctypes.c_size_t, pointer, pointer]),
        ("CreateProcessW", wintypes.BOOL, [wintypes.LPCWSTR, wintypes.LPWSTR, pointer, pointer, wintypes.BOOL, wintypes.DWORD, pointer,
                                           wintypes.LPCWSTR, pointer, ctypes.POINTER(_Started)]),
        ("ReadFile", wintypes.BOOL, [handle, pointer, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), pointer]),
        ("WriteFile", wintypes.BOOL, [handle, pointer, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), pointer]),
        ("WaitForSingleObject", wintypes.DWORD, [handle, wintypes.DWORD]),
        ("TerminateProcess", wintypes.BOOL, [handle, wintypes.UINT]),
        ("CloseHandle", wintypes.BOOL, [handle]),
    ):
        function = getattr(kernel, name)
        function.restype, function.argtypes = result, arguments
    return kernel


def _must(done):
    if not done:
        raise ctypes.WinError(ctypes.get_last_error())


class Terminal:
    """`command` running in a terminal of its own."""

    def __init__(self, command, cwd, env, columns=110, rows=60):
        kernel = self.kernel = _kernel()
        their_input, self.input, self.output, their_output = (wintypes.HANDLE() for _ in range(4))
        _must(kernel.CreatePipe(ctypes.byref(their_input), ctypes.byref(self.input), None, 0))
        _must(kernel.CreatePipe(ctypes.byref(self.output), ctypes.byref(their_output), None, 0))
        self.console = wintypes.HANDLE()
        kernel.CreatePseudoConsole(_Coord(columns, rows), their_input, their_output, 0, ctypes.byref(self.console))
        size = ctypes.c_size_t()
        kernel.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        _must(kernel.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)))
        # PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE
        _must(kernel.UpdateProcThreadAttribute(attributes, 0, 0x00020016, self.console, ctypes.sizeof(wintypes.HANDLE), None, None))
        startup = _StartupMore()
        startup.startup.cb = ctypes.sizeof(startup)
        # STARTF_USESTDHANDLES with none: the program takes the terminal's, not this process's redirected ones
        startup.startup.flags = 0x100
        startup.attributes = ctypes.addressof(attributes)
        block = ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in env.items()) + "\0")
        started = _Started()
        # EXTENDED_STARTUPINFO_PRESENT, CREATE_UNICODE_ENVIRONMENT
        _must(kernel.CreateProcessW(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(command)), None, None, False, 0x00080400,
                                    block, str(cwd), ctypes.byref(startup), ctypes.byref(started)))
        self.process = started.process
        for handle in (their_input, their_output, started.thread):
            kernel.CloseHandle(handle)
        self.screen, self.lock, self.written = Screen(columns, rows), threading.Lock(), []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        import codecs
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buffer, count = ctypes.create_string_buffer(65536), wintypes.DWORD()
        while self.kernel.ReadFile(self.output, buffer, len(buffer), ctypes.byref(count), None) and count.value:
            text = decoder.decode(buffer.raw[: count.value])
            with self.lock:
                self.written.append(text)
                self.screen.write(text)

    def type(self, text):
        data, count = text.encode(), wintypes.DWORD()
        _must(self.kernel.WriteFile(self.input, data, len(data), ctypes.byref(count), None))

    def shown(self):
        with self.lock:
            return self.screen.shown()

    def wait(self, text, seconds=60):
        """The screen once it shows `text` (a string, or a compiled pattern)."""
        deadline = time.time() + seconds
        while True:
            shown = self.shown()
            if (text.search(shown) if hasattr(text, "search") else text in shown):
                return shown
            if time.time() > deadline:
                raise AssertionError(f"the screen never showed {getattr(text, 'pattern', text)!r}:\n{shown}")
            time.sleep(0.05)

    def close(self):
        self.kernel.ClosePseudoConsole(self.console)
        if self.kernel.WaitForSingleObject(self.process, 15000):
            self.kernel.TerminateProcess(self.process, 1)
        self.reader.join(timeout=10)
        for handle in (self.input, self.output, self.process):
            self.kernel.CloseHandle(handle)
