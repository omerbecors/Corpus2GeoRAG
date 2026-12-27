"""big_json.load() must return exactly what json.load() returns, whatever size the pieces it reads in."""
import io
import json
import random

import pytest

import big_json

GRAPH_LIKE = {
    "directed": False, "multigraph": False, "graph": {},
    "nodes": [{"id": "Kyiv", "type": "GPE", "lat": 50.45, "lon": 30.52, "aliases": ["Kiev", "Київ"], "n": 12},
              {"id": "TEXT_1", "type": "TEXT", "text": 'He said "no" \\ and left.\n👍 Харків, [1] {2}, ]}', "index": 0},
              {"id": "TEXT_2", "type": "TEXT", "text": "", "source": None, "ok": True, "bad": False}],
    "links": [{"source": "Kyiv", "target": "TEXT_1", "relation": "MENTIONED_IN", "weight": 1e-3},
              {"source": "TEXT_1", "target": "TEXT_2", "relation": "NEXT", "weight": -7}],
}
CASES = [
    GRAPH_LIKE,
    {},
    {"nodes": [], "links": []},
    {"a": 123},                                   # a number as the last thing before the closing brace
    {"numbers": [1, 22, 333, 4444, -5.5, 6e7], "words": ["a", "", "]", ","], "nested": [[1, [2, 3]], {"k": [4]}]},
    {"mixed": [None, True, False, {"x": {"y": []}}], "after": "text"},
    [1, 2, {"a": [3]}],                           # not an object at the top: read as one value
    "just a string",
    12345,
]


@pytest.mark.parametrize("data", CASES)
@pytest.mark.parametrize("chunk_chars", [1, 2, 3, 7, 64, 1 << 20])
@pytest.mark.parametrize("dump", [{}, {"ensure_ascii": False}, {"indent": 2, "ensure_ascii": False},
                                  {"separators": (",", ":")}])
def test_same_as_json_load(data, chunk_chars, dump):
    text = json.dumps(data, **dump)
    assert big_json.load(io.StringIO(text), chunk_chars=chunk_chars) == json.loads(text)


def test_keeps_the_order_and_the_types():
    text = json.dumps(GRAPH_LIKE, ensure_ascii=False)
    out = big_json.load(io.StringIO(text), chunk_chars=5)
    assert list(out) == list(GRAPH_LIKE) and [n["id"] for n in out["nodes"]] == ["Kyiv", "TEXT_1", "TEXT_2"]
    assert out["links"][0]["weight"] == 1e-3 and isinstance(out["links"][1]["weight"], int)
    assert out["nodes"][1]["text"] == GRAPH_LIKE["nodes"][1]["text"]


def test_random_documents_at_random_piece_sizes():
    rnd = random.Random(7)

    def value(depth=0):
        kind = rnd.choice("nsfbld" if depth < 3 else "nsfb")
        if kind == "n":
            return rnd.choice([0, -1, 7, 10 ** 12, 3.25, -1e-9])
        if kind == "s":
            return "".join(rnd.choice('aб👍 "\\,:[]{}\n') for _ in range(rnd.randint(0, 9)))
        if kind == "f":
            return None
        if kind == "b":
            return rnd.random() < 0.5
        if kind == "l":
            return [value(depth + 1) for _ in range(rnd.randint(0, 4))]
        return {f"k{i}": value(depth + 1) for i in range(rnd.randint(0, 4))}

    for _ in range(300):
        doc = {f"key{i}": value() for i in range(rnd.randint(0, 5))}
        text = json.dumps(doc, ensure_ascii=rnd.random() < 0.5, indent=rnd.choice([None, 1]))
        assert big_json.load(io.StringIO(text), chunk_chars=rnd.randint(1, 40)) == doc


@pytest.mark.parametrize("text", ['{"a": [1, 2', '{"a": 1', '{"a" 1}', '{"a": [1 2]}', '{"a": 1} x', '{1: 2}', '{"a": tru}', ''])
def test_broken_files_raise_the_same_kind_of_error(text):
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)
    with pytest.raises(json.JSONDecodeError):
        big_json.load(io.StringIO(text), chunk_chars=4)
