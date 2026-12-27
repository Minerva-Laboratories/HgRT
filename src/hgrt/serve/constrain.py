"""Schema-constrained tool calls for the Qwen3.5 / 3.6 tool format (option; on by default for requests with tools).

The format is XML-like: <tool_call>\\n<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>\\n...</function>\\n</tool_call>.
String values are raw text (the server JSON-encodes them, so escaping is valid by construction: Python source with
quotes and newlines needs nothing from the model).  What can go wrong is structural, and that is what is constrained:
  - NAME must be one of the request's tools, P one of that tool's parameters;
  - a value whose schema type is not string (object, array, number, integer, boolean) must be JSON that can still
    become valid for its schema (object keys from its properties, value types, numbers, literals); once complete,
    only the closing "\\n</parameter>" may follow.
Per step only the most likely tokens are tried (top --cand); the first ones whose text keeps the reply valid are
allowed, the rest masked.  Outside these spots nothing is constrained."""
import json
import re

_NUM = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?$")
_NUM_PREFIX = re.compile(r"-?(0|[1-9]\d*)?(\.\d*)?([eE][+-]?\d*)?$")


def _type_ok(v, sch):
    t = (sch or {}).get("type")
    if t is None:
        return True
    if isinstance(t, list):
        return any(_type_ok(v, dict(sch, type=x)) for x in t)
    if t == "object":
        if not isinstance(v, dict):
            return False
        props = sch.get("properties") or {}
        if props and any(k not in props for k in v) and sch.get("additionalProperties") is False:
            return False
        if any(k not in v for k in sch.get("required") or []):
            return False
        return all(_type_ok(x, props.get(k)) for k, x in v.items())
    if t == "array":
        return isinstance(v, list) and all(_type_ok(x, sch.get("items")) for x in v)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "string":
        return isinstance(v, str)
    if t == "null":
        return v is None
    return True


class _P:
    """prefix parser: parse(s) -> True if s is a valid prefix of a JSON value matching the schema"""

    def __init__(self, s):
        self.s, self.i = s, 0

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def end(self):
        return self.i >= len(self.s)

    def value(self, sch):
        """-> 'done' (a complete value), 'open' (the text ended inside it); raises ValueError if invalid"""
        self.ws()
        if self.end():
            return "open"
        t = (sch or {}).get("type")
        c = self.s[self.i]
        if c == "{":
            if t not in (None, "object") and not (isinstance(t, list) and "object" in t):
                raise ValueError
            return self.obj(sch or {})
        if c == "[":
            if t not in (None, "array") and not (isinstance(t, list) and "array" in t):
                raise ValueError
            return self.arr(sch or {})
        if c == '"':
            if t not in (None, "string") and not (isinstance(t, list) and "string" in t):
                raise ValueError
            return self.string()
        if c in "-0123456789":
            if t not in (None, "number", "integer") and not (isinstance(t, list) and ({"number", "integer"} & set(t))):
                raise ValueError
            j = self.i
            while j < len(self.s) and self.s[j] in "-+.eE0123456789":
                j += 1
            tok = self.s[self.i:j]
            if t == "integer" and any(ch in tok for ch in ".eE"):
                raise ValueError
            if j == len(self.s):
                if not _NUM_PREFIX.match(tok):
                    raise ValueError
                self.i = j
                return "open"
            if not _NUM.match(tok):
                raise ValueError
            self.i = j
            return "done"
        for lit, ty in (("true", "boolean"), ("false", "boolean"), ("null", "null")):
            if lit.startswith(self.s[self.i:self.i + len(lit)]):
                if t not in (None, ty) and not (isinstance(t, list) and ty in t):
                    raise ValueError
                if len(self.s) - self.i < len(lit):
                    self.i = len(self.s)
                    return "open"
                self.i += len(lit)
                return "done"
        raise ValueError

    def string(self):
        self.i += 1
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                if self.i + 1 >= len(self.s):
                    self.i = len(self.s)
                    return "open"
                e = self.s[self.i + 1]
                if e == "u":
                    h = self.s[self.i + 2:self.i + 6]
                    if not all(x in "0123456789abcdefABCDEF" for x in h):
                        raise ValueError
                    if len(h) < 4:
                        self.i = len(self.s)
                        return "open"
                    self.i += 6
                    continue
                if e not in '"\\/bfnrt':
                    raise ValueError
                self.i += 2
                continue
            if c == '"':
                self.i += 1
                return "done"
            if c in "\n\r\t":                       # raw control characters are not JSON
                raise ValueError
            self.i += 1
        return "open"

    def obj(self, sch):
        props = sch.get("properties") or {}
        closed = sch.get("additionalProperties") is False or bool(props)
        self.i += 1
        seen = set()
        while True:
            self.ws()
            if self.end():
                return "open"
            if self.s[self.i] == "}":
                if any(k not in seen for k in sch.get("required") or []):
                    raise ValueError
                self.i += 1
                return "done"
            if seen:
                if self.s[self.i] != ",":
                    raise ValueError
                self.i += 1
                self.ws()
                if self.end():
                    return "open"
            if self.s[self.i] != '"':
                raise ValueError
            j = self.i
            if self.string() == "open":
                key = self.s[j + 1:]
                if closed and not any(p.startswith(key) for p in props):
                    raise ValueError
                return "open"
            key = json.loads(self.s[j:self.i])
            if closed and key not in props:
                raise ValueError
            seen.add(key)
            self.ws()
            if self.end():
                return "open"
            if self.s[self.i] != ":":
                raise ValueError
            self.i += 1
            if self.value(props.get(key)) == "open":
                return "open"

    def arr(self, sch):
        self.i += 1
        n = 0
        while True:
            self.ws()
            if self.end():
                return "open"
            if self.s[self.i] == "]":
                self.i += 1
                return "done"
            if n:
                if self.s[self.i] != ",":
                    raise ValueError
                self.i += 1
            if self.value(sch.get("items")) == "open":
                return "open"
            n += 1


def json_prefix(s, sch):
    """'done' (complete and valid; only whitespace may follow), 'open' (can still become valid) or None (invalid)"""
    p = _P(s)
    try:
        r = p.value(sch)
    except (ValueError, IndexError):
        return None
    if r == "done":
        p.ws()
        if not p.end():
            return None
        try:
            return "done" if _type_ok(json.loads(s), sch) else None
        except ValueError:
            return None
    return r


class ToolConstraint:
    CLOSE = "\n</parameter>"

    def __init__(self, tools, decode_one, cand=64):
        self.schema = {}
        for t in tools or []:
            f = t.get("function", t)
            self.schema[f.get("name")] = f.get("parameters") or {}
        self.decode_one, self.cand = decode_one, cand
        self.cache = {}
        self.issues = 0

    def piece(self, tok):
        s = self.cache.get(tok)
        if s is None:
            s = self.cache[tok] = self.decode_one(tok)
        return s

    def state(self, text):
        """the constrained spot at the end of text (the reply so far), or None"""
        i = text.rfind("<tool_call>")
        if i < 0 or "</think>" not in text[:i + 1] and "<think>" in text[:i]:
            return None
        blk = text[i:]
        f = blk.rfind("<function=")
        if f < 0:
            return None
        rest = blk[f + len("<function="):]
        if ">" not in rest:
            return ("name", rest, list(self.schema))
        name = rest[:rest.index(">")]
        props = (self.schema.get(name) or {}).get("properties") or {}
        p = blk.rfind("<parameter=")
        if p < 0 or p < f:
            return None
        prest = blk[p + len("<parameter="):]
        if ">" not in prest:
            return ("name", prest, list(props))
        pname = prest[:prest.index(">")]
        val = prest[prest.index(">") + 1:]
        sch = props.get(pname) or {}
        if sch.get("type") in (None, "string") or "</parameter>" in val:
            return None
        if not val.startswith("\n"):
            return ("lit", val, sch)
        return ("json", val[1:], sch)

    def ok(self, st, piece):
        kind, have, what = st
        s = have + piece
        if kind == "name":
            if ">" in s:
                return s[:s.index(">")] in what
            return any(w.startswith(s) for w in what)
        if kind == "lit":                                        # the "\n" opening a JSON value, then the value
            if not s.startswith("\n"):
                return "\n".startswith(s)
            return self.ok(("json", "", what), s[1:])
        p = _P(s)                                                # JSON value, then exactly "\n</parameter>"
        try:
            r = p.value(what)
        except (ValueError, IndexError):
            return False
        if r == "open":
            return True
        tail = s[p.i:]
        if not (self.CLOSE.startswith(tail) or tail.startswith(self.CLOSE)):
            return False
        try:
            return _type_ok(json.loads(s[:p.i]), what)
        except ValueError:
            return False

    def mask(self, logits, text):
        """logits (V,) numpy: masked in place where the reply would break the tool format / schema; -> True if masked"""
        st = self.state(text)
        if st is None:
            return False
        import numpy as np
        order = np.argpartition(-logits, self.cand)[:self.cand]
        order = order[np.argsort(-logits[order])]
        keep = [int(t) for t in order if self.ok(st, self.piece(int(t)))]
        if not keep:
            self.issues += 1                                     # nothing valid among the candidates: unconstrained
            return False
        v = logits[keep].copy()
        logits[:] = -np.inf
        logits[keep] = v
        return True
