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


def test_render_bool_args_as_model_writes_them():
    """past tool calls: a bool the model wrote as `false` is rendered back as `false`, not Python's `False`."""
    import os
    from transformers import AutoTokenizer
    import pytest
    from hgrt.serve.server import Backend
    if not os.environ.get("HGRT_MERCURIUS05"):
        pytest.skip("set HGRT_MERCURIUS05 (tokenizer and chat template)")
    be = Backend.__new__(Backend)
    be.tok = AutoTokenizer.from_pretrained(os.environ["HGRT_MERCURIUS05"])
    msgs = [{"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "reasoning_content": "run",
             "tool_calls": [{"id": "1", "type": "function", "function": {"name": "sh",
                             "arguments": '{"command": "ls", "risk": false, "n": 3, "x": null}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"}]
    text, _ = be.render({"messages": msgs})
    assert "<parameter=risk>\nfalse\n</parameter>" in text and "<parameter=x>\nnull\n</parameter>" in text
    assert "<parameter=n>\n3\n</parameter>" in text and "False" not in text


def test_loop_ratio_separates_loops_from_code():
    """HGRT_DEGEN_STOP's signal: real code/prose stays well above 0.10, a looping reply falls below it."""
    from pathlib import Path
    from hgrt.serve.server import loop_ratio
    src = Path(__file__).resolve().parents[1] / "src" / "hgrt"
    for f in ("serve/server.py", "serve/session.py", "mercurius_packed.py"):
        t = (src / f).read_text()
        worst = min(loop_ratio(t[:i]) for i in range(4096, len(t), 1024))
        assert worst > 0.12, (f, worst)
    lines = ['    print(f"compare(a, b) {op} 0 = {{compare(a, b) {op} 0}}")  # {v}\n'.format(op=o, v=v)
             for o, v in ((">", False), ("<", True), (">=", False), ("<=", True), ("==", False), ("!=", True))]
    assert loop_ratio("def demo():\n" + "".join(lines) * 40) < 0.10
    assert loop_ratio("1. `parse_range`, " + "`parse`, " * 600) < 0.10
    assert loop_ratio("x" * 100) is None
