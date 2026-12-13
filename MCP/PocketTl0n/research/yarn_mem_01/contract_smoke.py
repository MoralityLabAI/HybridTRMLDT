"""Synthetic YARN-MEM-01 contract smoke; no retrieval or model benchmark."""
import hashlib
import json
import unittest
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Event:
    root: str
    seq: int
    text: str

    @property
    def source_id(self):
        raw = json.dumps([self.root, self.seq, self.text], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Span:
    source_id: str
    start: int
    end: int
    quote: str


def visible(events, root, cutoff, revoked=frozenset()):
    return {e.source_id: e for e in events
            if e.root == root and e.seq <= cutoff and e.source_id not in revoked}


def span(event, start=0, end=None):
    end = len(event.text) if end is None else end
    return Span(event.source_id, start, end, event.text[start:end])


def verify_span(ref, snapshot):
    e = snapshot.get(ref.source_id)
    if e is None or e.source_id != ref.source_id:
        return False
    return (type(ref.start) is int and type(ref.end) is int
            and 0 <= ref.start < ref.end <= len(e.text)
            and e.text[ref.start:ref.end] == ref.quote)


def validate_note(note, snapshot):
    """Structural provenance only. A valid pointer cannot prove a paraphrase."""
    refs = note.get("refs", ())
    return (note.get("kind") in {"hypothesis", "observation", "correction", "procedure"}
            and bool(refs) and all(verify_span(r, snapshot) for r in refs))


EVENTS = (
    Event("toy-alpha", 1, "Hypothesis: the new cache helps long sequences."),
    Event("toy-alpha", 2, "Trial A: cache bypass failed; 0/12 exact matches."),
    Event("toy-alpha", 3, "Correction: the earlier trial used a stale tokenizer."),
    Event("toy-alpha", 4, "Future trial: fresh tokenizer yields 9/12 matches."),
    Event("toy-beta", 1, "Trial A: 12/12 exact matches on a different dataset."),
)


class ContractSmoke(unittest.TestCase):
    def setUp(self):
        self.snap = visible(EVENTS, "toy-alpha", 3)
        self.ref = span(EVENTS[1])

    def test_stable_id(self):
        self.assertEqual(EVENTS[1].source_id, replace(EVENTS[1]).source_id)
        self.assertNotEqual(EVENTS[1].source_id, replace(EVENTS[1], text="changed").source_id)
        self.assertNotEqual(EVENTS[1].source_id, replace(EVENTS[1], root="other").source_id)

    def test_original_negative(self):
        self.assertTrue(verify_span(self.ref, self.snap))
        self.assertIn("failed; 0/12", self.ref.quote)

    def test_future(self):
        self.assertFalse(verify_span(span(EVENTS[3]), self.snap))

    def test_other_root(self):
        self.assertFalse(verify_span(span(EVENTS[4]), self.snap))

    def test_tamper(self):
        self.assertFalse(verify_span(replace(self.ref, quote="success"), self.snap))
        self.assertFalse(verify_span(replace(self.ref, end=-1), self.snap))
        self.assertFalse(verify_span(replace(self.ref, start=True), self.snap))
        self.assertFalse(verify_span(self.ref, {self.ref.source_id: EVENTS[2]}))

    def test_correction_preserves_history(self):
        note = {"kind": "correction", "refs": [self.ref, span(EVENTS[2])]}
        self.assertTrue(validate_note(note, self.snap))
        self.assertTrue(verify_span(self.ref, self.snap))
        self.assertFalse(validate_note({"kind": "observation", "refs": []}, self.snap))

    def test_revocation(self):
        snap = visible(EVENTS, "toy-alpha", 3, {self.ref.source_id})
        self.assertFalse(validate_note({"kind": "correction", "refs": [self.ref, span(EVENTS[2])]}, snap))
        self.assertTrue(verify_span(span(EVENTS[2]), snap))

    def test_unicode_offsets(self):
        e = Event("toy-alpha", 3, "aλ🙂z")
        self.assertTrue(verify_span(span(e, 1, 3), visible([e], "toy-alpha", 3)))
        self.assertEqual(span(e, 1, 3).quote, "λ🙂")


if __name__ == "__main__":
    unittest.main(verbosity=2)
