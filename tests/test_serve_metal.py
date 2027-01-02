"""hgrt.serve.metal: the session against MetalEngine.generate, and the server over HTTP. Needs MLX and
HGRT_MERCURIUS05=<mercurius-packed-v1 checkpoint directory>."""
import http.client
import json
import os
import socket
import threading

import pytest

pytest.importorskip("mlx.core")
import torch                                                         # noqa: E402
CKPT = os.environ.get("HGRT_MERCURIUS05")
if not CKPT:
    pytest.skip("HGRT_MERCURIUS05 is not set", allow_module_level=True)
from http.server import ThreadingHTTPServer                          # noqa: E402
from hgrt.serve.metal import MetalBackend                            # noqa: E402
from hgrt.serve.server import make_handler                           # noqa: E402

GREEDY = dict(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0)
TMAX = 2048


@pytest.fixture(scope="module", params=["foveakv", "exact"])
def be(request):
    b = MetalBackend(CKPT, Tmax=TMAX, kv=request.param)
    yield b
    b.worker.shutdown()


@pytest.fixture(scope="module")
def ids(be):
    return be.tok(open(os.path.join(os.path.dirname(__file__), "metal_reference.txt")).read() * 2).input_ids


def on_worker(be, f):
    return be.worker.submit(f).result()


def decode(be, prompt, n=40, k=2, stop=(), **kw):
    s = be.session
    return on_worker(be, lambda: s.decode(s.feed(prompt), GREEDY, n, set(stop), k=k, **kw))


def fresh(be, prompt, n=40):
    """the plain greedy tokens of the engine for a new prompt."""
    def f():
        be.engine.m.reset()
        out = be.engine.m.generate(prompt, n, k=0)[0]
        be.session.__init__(be.engine.m, be.session.turn)
        return out
    return on_worker(be, f)


@pytest.mark.parametrize("P", [40, 1000, 1149])
def test_every_depth_gives_the_plain_tokens(be, ids, P):
    want = fresh(be, ids[:P])
    for k in (0, 1, 2, 3):
        assert decode(be, ids[:P], k=k)[0] == want, k                # from the second call on: the saved logits and a rollback
    assert be.session.stats["logit_hits"] == 3 and be.session.stats["prefilled"] == P


def test_stop_token_and_next_turn(be, ids):
    """a stop token inside a block is not fed; the next turn processes only its new tokens, like a run without drafts."""
    P, out = 1000, {}
    plain = fresh(be, ids[:P])
    stop = next(t for i, t in enumerate(plain) if i > 20 and t not in plain[:i])
    for k in (0, 3):
        on_worker(be, lambda: be.session.__init__(be.engine.m, be.session.turn))
        a, finish, _ = decode(be, ids[:P], k=k, stop=[stop])
        assert finish == "stop" and a == plain[:plain.index(stop)]
        before = dict(be.session.stats)
        out[k] = decode(be, ids[:P] + a + ids[:200], n=20, k=0)[0]
        assert be.session.stats["rollbacks"] == before["rollbacks"]
        assert be.session.stats["prefilled"] - before["prefilled"] == 200
    assert out[0] == out[3]


def test_rollback_to_an_earlier_prompt(be, ids):
    """a prompt that leaves the cached tokens goes back to a saved state, also before and after the first coded block."""
    a, b = ids[:900], ids[:900] + ids[300:800]
    on_worker(be, lambda: be.session.__init__(be.engine.m, be.session.turn))
    first = decode(be, a)[0], decode(be, b)[0]
    other = ids[:900] + ids[100:700]
    decode(be, other)
    assert be.session.stats["rollbacks"] >= 1
    assert (decode(be, a)[0], decode(be, b)[0]) == first


def test_sampling_with_drafts_keeps_the_distribution(be, ids):
    """the first two sampled tokens: frequencies with 2 drafts against those of plain sampling (the same saved state)."""
    p, n, freq = dict(temperature=1.5, top_p=0.9, top_k=5, min_p=0.0, presence_penalty=0.5), 300, {}
    gen = torch.Generator().manual_seed(0)

    def run(k):
        s, c = be.session, {}
        for _ in range(n):
            t = tuple(s.decode(s.feed(ids[:60]), p, 2, set(), generator=gen, k=k)[0])
            c[t] = c.get(t, 0) + 1
        return c
    for k in (0, 2):
        freq[k] = on_worker(be, lambda: run(k))
    tokens = set(freq[0]) | set(freq[2])
    chi2 = sum((freq[0].get(t, 0) - freq[2].get(t, 0)) ** 2 / (freq[0].get(t, 0) + freq[2].get(t, 0)) for t in tokens)
    dof = len(tokens) - 1
    assert dof >= 3 and chi2 < dof + 4 * (2 * dof) ** 0.5, (chi2, dof)


@pytest.fixture(scope="module")
def port(be):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(be))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def post(port, path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read().decode()


def chat(text, **kw):
    return {"messages": [{"role": "user", "content": text}], "temperature": 0, "presence_penalty": 0, "max_tokens": 60,
            "chat_template_kwargs": {"enable_thinking": False}, **kw}


def test_http_chat_stream_and_next_turn(port):
    body = chat("What is the capital of France? Answer in one short sentence.")
    code, r = post(port, "/v1/chat/completions", body)
    r = json.loads(r)
    text = r["choices"][0]["message"]["content"]
    assert code == 200 and "Paris" in text and r["choices"][0]["finish_reason"] == "stop"
    code, s = post(port, "/v1/chat/completions", {**body, "stream": True})
    events = [json.loads(x[6:]) for x in s.split("\n\n") if x.startswith("data: {")]
    assert "".join(e["choices"][0]["delta"].get("content") or "" for e in events) == text and s.endswith("data: [DONE]\n\n")
    body["messages"] += [{"role": "assistant", "content": text}, {"role": "user", "content": "And of Japan?"}]
    code, r = post(port, "/v1/chat/completions", body)
    assert "Tokyo" in json.loads(r)["choices"][0]["message"]["content"]
    first = json.loads(post(port, "/tokenize", {"content": "<|im_start|>user\n" + body["messages"][0]["content"] + "<|im_end|>\n"})[1])
    assert json.loads(r)["usage"]["prompt_tokens_details"]["cached_tokens"] == len(first["tokens"])


def test_http_tool_call(port):
    tool = {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    code, r = post(port, "/v1/chat/completions", chat("What is the weather in Madrid now? Use the tool.", tools=[tool], max_tokens=200))
    c = json.loads(r)["choices"][0]
    assert code == 200 and c["finish_reason"] == "tool_calls"
    call = c["message"]["tool_calls"][0]["function"]
    assert call["name"] == "get_weather" and "Madrid" in json.loads(call["arguments"])["city"]


def test_http_client_that_hangs_up(port, be):
    """the next request gives the same reply as before the interrupted one."""
    body = chat("Write a long story about a ship.", max_tokens=80)
    want = post(port, "/v1/chat/completions", body)[1]
    s = socket.create_connection(("127.0.0.1", port))
    data = json.dumps({**body, "stream": True, "max_tokens": 1500}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
    assert b"200" in s.recv(300)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")       # close with a reset
    s.close()
    got = post(port, "/v1/chat/completions", body)[1]
    assert json.loads(got)["choices"] == json.loads(want)["choices"]
    assert be.engine.m.pos == len(be.session.tokens)


def test_http_errors(port):
    code, r = post(port, "/v1/chat/completions", chat("word " * TMAX))
    assert code == 400 and json.loads(r)["error"]["type"] == "exceed_context_size_error"
    assert post(port, "/nothing", {})[0] == 404
    assert json.loads(post(port, "/v1/chat/completions", chat("Say hi."))[1])["choices"][0]["message"]["content"]
