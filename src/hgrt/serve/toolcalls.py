"""Parse a Qwen3.5-format reply (as rendered by the official chat template) into reasoning, content and tool calls.

The reply after the generation prompt `<|im_start|>assistant\\n<think>\\n` is

    REASONING</think>\\n\\nCONTENT<tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n...</function>\\n</tool_call>...

Small models sometimes break this markup. Measured in our runs (reports/harness_v5_notes/format_audit/FINDINGS.md):
69 calls had `</parameter` without its `>` (or no closing tag), and llama.cpp's parser then swallowed the
following text, other tool calls included, into one argument, which was written to files. Here a parameter value ends at the
first of: `</parameter>`, `</parameter` at a line end, the next `<parameter=`, `</function>`, `</tool_call>`,
`<tool_call>`. A value therefore never contains chat markup. Each repair is recorded in `issues`, so the caller can report
it to the model as a fact.
"""
import json
import re

CALL_OPEN = "<tool_call>"
_FUNC = re.compile(r"<function=([^>\n]*)>?")
_PARAM = re.compile(r"<parameter=([^>\n]*)>?")
_END_VALUE = re.compile(r"</parameter>|</parameter(?=\s*\n|\s*$)|<parameter=|</function>|</tool_call>|<tool_call>")
MARKUP = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>|</?tool_call>|<function=|</function>|<parameter=|</parameter|</?tool_response>")


def split_reasoning(text, thinking=True):
    """-> (reasoning, rest). With thinking, the generation prompt already opened <think>."""
    if not thinking:
        return "", text
    i = text.find("</think>")
    if i < 0:
        return text.strip("\n"), ""                  # reply ended inside the reasoning (length): no content
    return text[:i].strip("\n"), text[i + len("</think>"):].lstrip("\n")


def _convert(value, ptype):
    """the official Qwen3.5 parser's typing: strings stay, other declared types are parsed as JSON where possible."""
    if ptype in (None, "string"):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def parse_reply(text, tools=None, thinking=True):
    """-> dict(reasoning, content, tool_calls=[{name, arguments (dict)}], issues=[str])"""
    reasoning, rest = split_reasoning(text, thinking)
    issues = []
    i = rest.find(CALL_OPEN)
    content = (rest if i < 0 else rest[:i]).strip()
    schema = {}
    for t in tools or []:
        f = t.get("function", t)
        schema[f.get("name")] = (f.get("parameters") or {}).get("properties") or {}
    calls = []
    pos = i
    while pos is not None and pos >= 0:
        start = pos + len(CALL_OPEN)
        nxt = rest.find(CALL_OPEN, start)
        block = rest[start:] if nxt < 0 else rest[start:nxt]
        m = _FUNC.search(block)
        if not m:
            issues.append("a <tool_call> without <function=...>; ignored")
        else:
            name = m.group(1).strip()
            if not m.group(0).endswith(">"):
                issues.append(f"<function={name} without its closing '>'")
            args, j = {}, m.end()
            while True:
                p = _PARAM.search(block, j)
                if not p:
                    break
                pname = p.group(1).strip()
                e = _END_VALUE.search(block, p.end())
                end = len(block) if e is None else e.start()
                tag = None if e is None else e.group(0)
                value = block[p.end():end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                if tag != "</parameter>":
                    issues.append(f"parameter '{pname}' of {name} closed by {tag or 'the end of the reply'!r}, "
                                  f"not '</parameter>'")
                if MARKUP.search(value):
                    issues.append(f"parameter '{pname}' of {name} contains chat markup "
                                  f"({MARKUP.search(value).group(0)!r})")
                args[pname] = _convert(value, (schema.get(name, {}).get(pname) or {}).get("type"))
                j = end + (len(tag) if tag in ("</parameter>",) or (tag or "").startswith("</parameter") else 0)
            if "</function>" not in block:
                issues.append(f"{name}: no </function>")
            calls.append({"name": name, "arguments": args})
        pos = nxt if nxt >= 0 else None
    tail = rest[rest.rfind("</tool_call>") + len("</tool_call>"):].strip() if calls and "</tool_call>" in rest else ""
    if tail:
        issues.append("text after the last tool call (the format allows reasoning only BEFORE calls); dropped: "
                      + repr(tail[:80]))
    return {"reasoning": reasoning, "content": content, "tool_calls": calls, "issues": issues}
