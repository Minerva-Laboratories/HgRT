"""Replay only the fixed portion of exact nested attention."""
import torch


class PageRankGraph:
    """One live page count per cache. The query and exact-window LSE change every step."""

    def __init__(self, cache, q, base, pages, count):
        self.pages = pages
        self.count = count
        self.q = q.contiguous().clone()
        self.base = base.contiguous().clone()
        self.graph = torch.cuda.CUDAGraph()
        # Keep captured summary allocations alive and detect replacement after restore.
        self.buffers = self._buffers(cache)
        current = torch.cuda.current_stream(q.device)
        stream = torch.cuda.Stream(device=q.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self._run(cache)
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._run(cache)
            finally:
                self.graph.capture_end()
        current.wait_stream(stream)

    @staticmethod
    def _buffers(c):
        summary = (c.smu, c.U) if c.sbits == 32 else (c.sq, c.ss)
        return (*summary, c.lamres, c._scores, c._sel)

    def matches(self, c, pages, count):
        return (self.pages == pages and self.count == count and
                all(x is y for x, y in zip(self.buffers, self._buffers(c))))

    def _run(self, c):
        c._psc(self.q, self.pages, lambda _: self.base, self.pages)
        c._select_pages(None, self.pages, self.count)

    def replay(self, q, base):
        self.q.copy_(q)
        self.base.copy_(base)
        self.graph.replay()


def rank_pages(c, q, pages, count):
    """Keep the variable-length exact window and all refinement reductions outside capture."""
    from .stack import D, G
    q = q.float()
    base = c._base_eager((q * c.scale).view(c.Hkv, G, D))
    graph = getattr(c, "_page_rank_graph", None)
    if graph is None or not graph.matches(c, pages, count):
        c._page_rank_graph = None
        c._page_rank_graph = graph = PageRankGraph(c, q, base, pages, count)
    graph.replay(q, base)
