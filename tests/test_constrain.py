import json

import numpy as np

from hgrt.serve.constrain import ToolConstraint, json_prefix

RISK = {"type": "object", "properties": {"danger": {"type": "string"}, "hurt": {"type": "number"},
                                         "die": {"type": "number"}}, "required": ["danger", "hurt", "die"]}
TOOLS = [{"type": "function", "function": {"name": "play", "parameters": {"type": "object", "properties": {
    "plan": {"type": "string"}, "risk": RISK, "program": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "wait", "parameters": {"type": "object", "properties": {
             "seconds": {"type": "number"}}}}}]


def test_json_prefix():
    ok = '{"danger": "rain \\"soon\\"", "hurt": 0.25, "die": 1e-2}'
    for i in range(len(ok)):
        assert json_prefix(ok[:i], RISK) == "open", ok[:i]
    assert json_prefix(ok, RISK) == "done"
    assert json_prefix('{"danger": "x", "hurt": 0.2}', RISK) is None          # "die" required
    assert json_prefix('{"dang', RISK) == "open" and json_prefix('{"dx', RISK) is None
    assert json_prefix('{"hurt": "a', RISK) is None                           # number expected
    assert json_prefix('{"danger": "a\nb"', RISK) is None                     # raw newline in a string
    assert json_prefix("0.", {"type": "number"}) == "open" and json_prefix("0.5x", {"type": "number"}) is None


def test_mask_walks_a_valid_call():
    """a fake vocabulary of pieces; greedy with the mask spells a valid call even when the top token is invalid"""
    pieces = ["<tool_call>", "\n<function=", "play", "pla", "y>", ">", "\n<parameter=", "risk", "program", ">\n",
              '{"', "danger", '":', ' "', "rain", '",', ' "hurt', ' 0.3', ', "die', '": ', "0.1", "}", "\n</parameter>",
              "</function>", "x", "import os\nprint('a\"b')", "\n"]
    c = ToolConstraint(TOOLS, lambda t: pieces[t], cand=len(pieces) - 1)
    # the "model" always prefers "x" (invalid inside the JSON value), then follows a script
    script = ["<tool_call>", "\n<function=", "play", ">", "\n<parameter=", "risk", ">\n", '{"', "danger", '":', ' "',
              "rain", '",', ' "hurt', '": ', " 0.3", ', "die', '": ', "0.1", "}", "\n</parameter>"]
    text = ""
    for want in script:
        lg = np.zeros(len(pieces), np.float32)
        lg[pieces.index("x")] = 5.0
        lg[pieces.index(want)] = 4.0
        masked = c.mask(lg, text)
        got = pieces[int(lg.argmax())]
        st = c.state(text)
        if st is not None and not c.ok(st, "x"):           # "x" invalid here (structure, numbers): masked away
            assert masked and got == want, (text, got, want)
        text += want
    args = text.split("<parameter=risk>\n")[1].split("\n</parameter>")[0]
    assert json.loads(args)["hurt"] == 0.3


def test_close_and_lit():
    c = ToolConstraint(TOOLS, None)
    base = "<tool_call>\n<function=play>\n<parameter=risk>"
    assert c.ok(c.state(base), '\n{"')
    assert not c.ok(c.state(base), '\n{x')
    done = base + '\n{"danger": "a", "hurt": 0, "die": 0}'
    assert c.ok(c.state(done), "\n</")
    assert c.ok(c.state(done + "\n"), "</parameter>")
    assert not c.ok(c.state(done), " x")
    assert c.state(base.replace("risk", "program")) is None          # string parameters are free text
    assert c.ok(c.state("<tool_call>\n<function="), "pl") and not c.ok(c.state("<tool_call>\n<function="), "run")


def test_real_tokenizer_long_play_call():
    """an 11.8K-char play call (Python with quotes, backslashes, newlines; the risk object) in the model's own tokens:
    the mask never rejects the true next token, rejects broken JSON, and the server's arguments are valid JSON"""
    import os
    import random

    import pytest
    cfg = os.environ.get("HGRT_MOE_CFG", "")                  # a Qwen3.6-35B-A3B tokenizer / config directory
    if not os.path.isdir(cfg):
        pytest.skip("set HGRT_MOE_CFG to run")
    from transformers import AutoTokenizer

    from hgrt.serve.toolcalls import parse_reply
    tok = AutoTokenizer.from_pretrained(cfg)
    rng = random.Random(0)
    lines = []
    while sum(len(x) + 1 for x in lines) < 11800:
        lines.append(rng.choice(['    print("he said \\"run\\"")', "    s = 'a\\\\b' + \"\\n\"", "def f(x):",
                                 "    return {'k': [1, 2.5, None]}", "    # <think> isn't markup here: json \"{}\"",
                                 "    path = r'C:\\temp\\x'", "\ttabbed = True"]))
    program = "\n".join(lines)
    risk = '{"danger": "lizard \\"pink\\" near pipe", "hurt": 0.35, "die": 0.05}'
    reply = ("plan it</think>\n\n<tool_call>\n<function=play>\n<parameter=plan>\ngo left\n</parameter>\n"
             f"<parameter=risk>\n{risk}\n</parameter>\n<parameter=program>\n{program}\n</parameter>\n</function>\n"
             "</tool_call>")
    ids = tok(reply, add_special_tokens=False)["input_ids"]
    c = ToolConstraint(TOOLS, lambda t: tok.decode([t]))
    bad = tok("x", add_special_tokens=False)["input_ids"][0]
    checked = blocked = 0
    for i in range(len(ids)):
        text = tok.decode(ids[:i])
        st = c.state(text) if "</think>" in text else None
        if st is None:
            continue
        assert c.ok(st, tok.decode([ids[i]])), (text[-60:], tok.decode([ids[i]]))
        checked += 1
        blocked += not c.ok(st, "x")
    assert checked > 20 and blocked > 10
    r = parse_reply(reply, TOOLS, thinking=True)
    (call,) = r["tool_calls"]
    args = json.loads(json.dumps(call["arguments"], ensure_ascii=False))
    assert args["program"] == program and args["risk"]["hurt"] == 0.35 and len(args["program"]) >= 11800
