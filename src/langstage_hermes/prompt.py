"""Reading one message at the ``chat`` prompt (gh #280).

``input()`` returns one line, so a pasted email became one agent turn per line and a
pasted ``/yolo`` line ran as a command. A terminal delivers a paste as a burst: when more
input is already waiting right after a line, the lines are one message. (langstage-cli
reads its prompt the same way.)
"""

from __future__ import annotations

import select
import sys
import time

try:  # Line editing and Up-arrow history for input(); not available on Windows, whose console has both.
    import readline  # noqa: F401
except ImportError:
    pass

#: How long to wait for the rest of a paste after each line. A person can't type the
#: next key this fast after Enter; a terminal delivering a paste always does.
PASTE_GAP_SECONDS = 0.05

#: Opens and closes a typed multi-line message.
BLOCK_FENCE = '"""'


def stdin_has_pending(timeout: float = PASTE_GAP_SECONDS) -> bool:
    """Whether more terminal input is already waiting (the rest of a paste).

    False when stdin isn't a terminal or can't be asked: each line then stands alone.
    """
    try:
        if not sys.stdin.isatty():
            return False
        if sys.platform == "win32":
            import msvcrt

            deadline = time.monotonic() + timeout
            while not msvcrt.kbhit():
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.005)
            return True
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return bool(ready)
    except Exception:
        return False


def _read_block(first: str) -> str:
    """The rest of a fenced block whose opening line (after the fence) is ``first``."""
    lines = [first] if first.strip() else []
    while True:
        try:
            line = input("… ")
        except EOFError:
            break
        if line.rstrip().endswith(BLOCK_FENCE):
            last = line.rstrip()[: -len(BLOCK_FENCE)]
            if last.strip():
                lines.append(last)
            break
        lines.append(line)
    return "\n".join(lines)


def read_message(prompt: str = "> ") -> tuple[str, bool]:
    '''Read one message: ``(text, multiline)``.

    - A line on its own is a message or a slash command, as before.
    - A paste is one message with its line breaks and indentation. ``multiline`` is
      True, so a line in it that starts with ``/`` is text, never a command.
    - A typed line that starts with """ opens a block that ends at a line ending with
      """. Inside a paste, """ is just text.
    '''
    lines = [input(prompt)]
    while stdin_has_pending():
        try:
            lines.append(input(""))
        except EOFError:
            break
    text = "\n".join(lines)
    stripped = text.strip()
    if "\n" in stripped:
        return text.strip("\n").rstrip(), True
    if stripped.startswith(BLOCK_FENCE):
        body = stripped[len(BLOCK_FENCE) :]
        if body.strip() and body.endswith(BLOCK_FENCE):
            body = body[: -len(BLOCK_FENCE)]
        else:
            body = _read_block(body.lstrip(" "))
        return body.strip("\n").rstrip(), True
    return stripped, False
