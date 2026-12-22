"""hgrt.serve.toolcalls.parse_reply on well-formed replies and on the malformed shapes seen in our runs."""
import sys
sys.path.insert(0, "src")
from hgrt.serve.toolcalls import parse_reply, MARKUP

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"properties": {
    "file_path": {"type": "string"}, "offset": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "write_code", "parameters": {"properties": {
             "module": {"type": "string"}, "code": {"type": "string"}}}}}]


def call(name, **kw):
    s = f"<tool_call>\n<function={name}>\n"
    for k, v in kw.items():
        s += f"<parameter={k}>\n{v}\n</parameter>\n"
    return s + "</function>\n</tool_call>"


def test_wellformed():
    r = parse_reply("plan it\n</think>\n\nReading.\n\n" + call("read_file", file_path="/w/a.py", offset=10)
                    + "\n" + call("read_file", file_path="/w/b.py"), TOOLS)
    assert r["reasoning"] == "plan it" and r["content"] == "Reading." and not r["issues"]
    assert r["tool_calls"] == [{"name": "read_file", "arguments": {"file_path": "/w/a.py", "offset": 10}},
                               {"name": "read_file", "arguments": {"file_path": "/w/b.py"}}]


def test_multiline_value_kept_exactly():
    code = "def f():\n    return 1\n\n\nx = '<b>'\n"
    r = parse_reply("t</think>\n\n" + call("write_code", module="m.py", code=code), TOOLS)
    assert r["tool_calls"][0]["arguments"]["code"] == code and not r["issues"]


def test_missing_gt_on_closing_tag():
    # seen: `"module":"minisheet/home.py\n</parameter\n</function>\n</tool_call>\n\nLet me try...<tool_call>...`
    raw = ("t</think>\n\n<tool_call>\n<function=write_code>\n<parameter=code>\nx = 1\n</parameter>\n"
           "<parameter=module>\nminisheet/home.py\n</parameter\n</function>\n</tool_call>\n\nLet me try another way:\n\n"
           + call("read_file", file_path="/w/tests/test_e.py"))
    r = parse_reply(raw, TOOLS)
    a = r["tool_calls"][0]["arguments"]
    assert a == {"code": "x = 1", "module": "minisheet/home.py"}, a
    assert r["tool_calls"][1] == {"name": "read_file", "arguments": {"file_path": "/w/tests/test_e.py"}}
    assert any("closed by" in s for s in r["issues"])


def test_no_closing_tags_then_next_call():
    raw = "t</think>\n\n<tool_call>\n<function=write_code>\n<parameter=code>\nprint(1)\n" + call("read_file", file_path="/w/x")
    r = parse_reply(raw, TOOLS)
    assert r["tool_calls"][0]["arguments"] == {"code": "print(1)"}
    assert r["tool_calls"][1]["arguments"] == {"file_path": "/w/x"}


def test_values_never_contain_markup():
    raw = ("t</think>\n\n<tool_call>\n<function=write_code>\n<parameter=code>\nA\n</think>\n<parameter=module>\nm\n"
           "</function>\n</tool_call>")
    r = parse_reply(raw, TOOLS)
    assert r["tool_calls"][0]["arguments"] == {"code": "A\n</think>", "module": "m"}
    assert any("contains chat markup" in s for s in r["issues"]), r["issues"]


def test_reply_ends_in_reasoning():
    r = parse_reply("still thinking about it", TOOLS)
    assert r["reasoning"] == "still thinking about it" and r["content"] == "" and r["tool_calls"] == []


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
