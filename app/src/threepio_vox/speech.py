"""Shared sentence buffering for WAV output, Wyoming full text, and incremental input."""

import re
import wave
from contextlib import closing
from pathlib import Path

from .engine import RATE

MAX_CHARS = 3000
BOUNDARY = re.compile(r"""[.!?]+["')\]]*(?=\s|$)|\n""")


class Sentences:
    def __init__(self):
        self.pending = ""
        self.count = 0

    def feed(self, fragment, final=False):
        if not isinstance(fragment, str) or self.count + len(fragment) > MAX_CHARS:
            raise ValueError("Expected up to 3000 characters")
        self.count += len(fragment)
        self.pending += fragment
        while self.pending:
            cut = 0
            for match in BOUNDARY.finditer(self.pending):
                prefix = self.pending[: match.end()].strip()
                if re.search(
                    r"\b(?:mr|mrs|ms|dr|prof|st|e\.g|i\.e)\.$", prefix, re.IGNORECASE
                ):
                    continue
                if match.end() == len(self.pending) and re.search(r"\d\.$", prefix):
                    continue
                if len(prefix) >= 12 or "\n" in match.group():
                    cut = match.end()
                    break
            if len(self.pending) > 155 and (not cut or cut > 155):
                cut = self.pending.rfind(" ", 65, 126)
                if cut == -1:
                    cut = 125
            if not cut:
                if not final:
                    break
                cut = len(self.pending)
            text = " ".join(self.pending[:cut].split())
            self.pending = self.pending[cut:].lstrip()
            if any(c.isalnum() for c in text):
                yield text


def wav(voice, text, output: Path):
    parts = list(Sentences().feed(text, final=True))
    if not parts:
        raise ValueError("Provide text containing letters or numbers")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        try:
            with wave.open(f, "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                for phrase in parts:
                    before = audio.getnframes()
                    with closing(voice.chunks(phrase)) as chunks:
                        for pcm in chunks:
                            audio.writeframesraw(pcm)
                    if audio.getnframes() == before:
                        raise ValueError("Model returned empty audio")
                return audio.getnframes() / RATE
        except BaseException:
            f.close()
            output.unlink(missing_ok=True)
            raise
