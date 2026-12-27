"""json.load() for a file too big to hold as one string: it reads the text in pieces.

json.load() first reads the whole file into one Python string. The knowledge graph is 350 million characters,
and one emoji in it makes Python keep every character in 4 bytes: 1.3 GB for the text alone, next to the
parsed data. Loading the graph peaked at 3.0 GB that way (measured 2026-12-27), more than the 2.7 GB a free
Streamlit Community Cloud app may use, so the hosted app was stopped while starting (PUBLISH_WEB_LINK.md).

load() returns exactly what json.load() returns, but holds about a megabyte of text at a time: the lists at the
top level of the file (the graph's "nodes" and "links") are read one item at a time.
"""
import json
import re

CHUNK_CHARS = 1 << 20
SHARED_VALUE_CHARS = 40    # string values up to this length are kept once (ids, types, relation names)
_SPACE = re.compile(r"[ \t\n\r]*")
_NUMBER_REST = re.compile(r"[0-9.eE+-]*")


def _shared_strings():
    """An object_pairs_hook that keeps one copy of every key and of every short string value.

    json.load() keeps one copy of each key by itself, but only within one call, and this module makes one call
    per item: without sharing, every node and link carried its own "id", "source", "relation"..., and the graph
    took 0.65 GB more. Short values repeat as much (a link's "source" and "target" are node ids)."""
    seen: dict = {}
    share = seen.setdefault

    def hook(pairs):
        return {share(k, k): share(v, v) if type(v) is str and len(v) <= SHARED_VALUE_CHARS else v
                for k, v in pairs}
    return hook


class _Text:
    """The file's text, a piece at a time: `buf` holds what hasn't been used yet, from `pos` on."""

    def __init__(self, f, chunk_chars: int):
        self.f, self.chunk_chars, self.buf, self.pos, self.ended = f, chunk_chars, "", 0, False
        self.decoder = json.JSONDecoder(object_pairs_hook=_shared_strings())

    def more(self) -> bool:
        """Drop the text already used and read the next piece. False at the end of the file."""
        piece = self.f.read(self.chunk_chars)
        if not piece:
            self.ended = True
            return False
        self.buf, self.pos = self.buf[self.pos:] + piece, 0
        return True

    def peek(self) -> str:
        """The next character that isn't white space, without using it; "" at the end of the file."""
        while True:
            self.pos = _SPACE.match(self.buf, self.pos).end()
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self.more():
                return ""

    def take(self, char: str) -> None:
        if self.peek() != char:
            found = self.peek() or "the end of the file"
            raise json.JSONDecodeError(f"Expecting {char!r}, found {found!r}", self.buf, self.pos)
        self.pos += 1

    def value(self):
        """The whole JSON value that starts at the next character."""
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buf, self.pos)
                # A value that runs up to the end of the text read so far may be cut short: 12 of 123, and for a
                # number also -5 of "-5." or 6 of "6e", where the decoder stops before the unfinished part.
                is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
                reach = _NUMBER_REST.match(self.buf, end).end() if is_number else end
                if reach < len(self.buf) or self.ended:
                    self.pos = end
                    return value
            except json.JSONDecodeError:
                if self.ended:
                    raise
            self.more()


def load(f, chunk_chars: int = CHUNK_CHARS):
    """What json.load(f) returns, for a file opened as text. The file's top level is read key by key, and a list
    there item by item, so the text is never held whole."""
    text = _Text(f, chunk_chars)
    if text.peek() != "{":
        return text.value()
    text.take("{")
    out: dict = {}
    while text.peek() != "}":
        if out:
            text.take(",")
        key = text.value()
        if not isinstance(key, str):
            raise json.JSONDecodeError("Expecting a property name in double quotes", text.buf, text.pos)
        text.take(":")
        if text.peek() == "[":
            text.take("[")
            items: list = []
            while text.peek() != "]":
                if items:
                    text.take(",")
                items.append(text.value())
            text.take("]")
            out[key] = items
        else:
            out[key] = text.value()
    text.take("}")
    if text.peek():
        raise json.JSONDecodeError("Extra data", text.buf, text.pos)
    return out
