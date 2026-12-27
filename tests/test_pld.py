"""Session.PromptLookup (prompt-lookup drafts, CPU): the continuation of the latest earlier occurrence of the last n
tokens, stale entries after a rollback ignored, the match-length bin, and the depth choice against a rate."""
from hgrt.serve.session import PromptLookup


def test_propose_latest_occurrence_and_bins():
    p = PromptLookup(7)
    toks = [5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 5, 6, 7, 8]
    chain, b = p.propose(toks, 9, 7)                     # key (7, 8, 9): continuation of position 5
    assert chain == [10, 11, 12, 1, 2, 5, 6] and b == 1  # match of 5 tokens (5 6 7 8 9) -> bin [4, 8)
    chain, _ = p.propose(toks + [9], 10, 3)
    assert chain == [11, 12, 1]
    p.truncate(0)                                        # a new context (as Session._rollback)
    toks2 = [3, 4, 5, 3, 4]
    chain, b = p.propose(toks2, 5, 7)                    # latest occurrence of (3, 4, 5) -> [3, 4]
    assert chain == [3, 4] and b == 0


def test_no_match_and_rollback():
    p = PromptLookup(4)
    assert p.propose([1, 2, 3], 4, 4) == ([], 0)
    toks = [1, 2, 3, 4, 1, 2, 3]
    assert p.propose(toks, 4, 4)[0] == [1, 2, 3]
    p.truncate(3)
    assert p.propose(toks[:3], 9, 4) == ([], 0)          # after a rollback: entries past the cache are stale
    assert p.propose([1, 2, 3, 7, 7, 1, 2], 3, 4)[0] == [7, 7, 1, 2]


def test_choose():
    p = PromptLookup(7)
    flat = lambda M, T: 0.010 + 0.0001 * M               # verification nearly flat in M (short context)
    for _ in range(50):                                  # every lookup draft accepted so far
        p.end(7, 7, 2)
    assert p.choose(7, 2, 1000, flat, 50.0) == 7
    steep = lambda M, T: 0.010 * M                       # verification linear in M: never beats a fast MTP rate
    assert p.choose(7, 2, 1000, steep, 1000.0) == 0
