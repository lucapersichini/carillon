#!/usr/bin/env python3
"""Builds the text that the approximation test scores (ADR 0079): sentences of the project's own English documents.

Every document of docs/adr and docs/benchmarks is read in name order, outside the code fences; the lines of a paragraph are joined
and cut into sentences. A sentence is prose when it is at least 60 characters long, has at least 10 words, is not a table row or a
heading, and mentions nothing that looks like an identifier of the cloud account (a 12-digit number, "arn:", an instance, volume
or image id, a host name). The markup is dropped (backticks, emphasis, the target of a link). One sentence in every `--every`
(default 12) is kept, up to `--limit` bytes, so that the first few thousand tokens of the text, which is all that is scored, come
from all the documents and not from the first one. The text is the same for every setting of the test, so the comparison between
settings does not depend on it; its hash is recorded with the results.

    python benchmarks/teacher-text.py OUTPUT [--every 12] [--limit 40000]
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IDENTIFIER = re.compile(r"\b\d{12}\b|@")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
MARKUP = re.compile(r"[`*_]")
SPACES = re.compile(r"\s+")
LIST_MARK = re.compile(r"^(?:[-+]|\d+\.)\s+")


def clean(text):
    return SPACES.sub(" ", MARKUP.sub("", LINK.sub(r"\1", text))).strip()


def prose(sentence):
    if len(sentence) < 60 or len(sentence.split()) < 10 or IDENTIFIER.search(sentence):
        return None
    if sentence.count("/") > 2 or "\\" in sentence or "|" in sentence or sentence.count("=") > 1:
        return None
    return sentence


def paragraphs(path):
    fenced, current = False, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("```"):
            fenced = not fenced
            continue
        text = raw.strip()
        if fenced or not text or text.startswith(("|", "#", ">", "<")):
            if current:
                yield " ".join(current)
                current = []
            continue
        current.append(LIST_MARK.sub("", text))
    if current:
        yield " ".join(current)


def build(every, limit):
    sentences = []
    for folder in ("docs/adr", "docs/benchmarks"):
        for path in sorted((ROOT / folder).glob("*.md")):
            for paragraph in paragraphs(path):
                for sentence in SENTENCE_END.split(clean(paragraph)):
                    if line := prose(sentence):
                        sentences.append(line)
    kept, size = [], 0
    for line in sentences[::every]:
        if size + len(line) + 1 > limit:
            break
        kept.append(line)
        size += len(line) + 1
    return "\n".join(kept) + "\n", len(sentences)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--every", type=int, default=12)
    parser.add_argument("--limit", type=int, default=40000)
    args = parser.parse_args()
    if args.every < 1 or not 1000 <= args.limit <= 1 << 20:
        sys.exit("every is at least 1 and the limit from 1,000 bytes to 1 MiB")
    text, available = build(args.every, args.limit)
    if len(text) < 8000:
        sys.exit("not enough prose: %d bytes" % len(text))
    data = text.encode("utf-8")
    Path(args.output).write_bytes(data)
    print("prose sentences %d, kept %d bytes, sha256 %s" % (available, len(data), hashlib.sha256(data).hexdigest()))


if __name__ == "__main__":
    main()
