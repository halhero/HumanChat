from types import SimpleNamespace

from human_chat.tool_registry import RegisteredTool, ToolPolicy, ToolRegistry
from human_chat.tool_search import ToolSearch


def registry(*names):
    return ToolRegistry([RegisteredTool(SimpleNamespace(name=n, description=n), "test", ToolPolicy(requires_confirmation=False)) for n in names])


def test_partial_index_repair_keeps_row_identity_and_raw_cutoff():
    calls = []

    class Embeddings:
        def embed_documents(self, texts):
            calls.append(texts)
            return {
                ("a: a", "b: b", "c: c", "d: d", "e: e"):
                    [[1, 0], [], [0.2999, 0.95397], [0.8, 0.6], [0.6, 0.8]],
                ("b: b",): [[0, 2]],
                ("x", "y"): [[3, 0], [0, 1]],
            }[tuple(texts)]

    search = ToolSearch(registry("a", "b", "c", "d", "e", "ask_user"), Embeddings())
    first, second = search.search(["x", "y"])
    assert first.partial_coverage and second.partial_coverage
    assert [c["name"] for c in first.candidates] == ["a", "d", "e"]
    first, second = search.search(["x", "y"])
    assert not first.partial_coverage
    assert [c["name"] for c in second.candidates] == ["b", "c", "e"]
    assert calls[2:] == [["b: b"], ["x", "y"]]


def test_unpairable_batch_and_query_failure_do_not_corrupt_index():
    class Embeddings:
        batches = iter([[[1, 0]], [[1, 0], [0, 1]], RuntimeError(), [[-1, -1]]])

        def embed_documents(self, texts):
            batch = next(self.batches)
            if isinstance(batch, Exception):
                raise batch
            return batch

    search = ToolSearch(registry("a", "b"), Embeddings())
    assert search.search(["q"])[0].error
    assert search.search(["q"])[0].error
    result, = search.search(["q"])
    assert not result.error and not result.candidates and not result.partial_coverage


def test_cutoff_is_applied_before_rounding():
    class Embeddings:
        def embed_documents(self, texts):
            xs = [0.29999, 0.30] if len(texts) == 2 else [1.0]
            return [[x, (1 - x*x)**0.5] for x in xs]

    result, = ToolSearch(registry("below", "at"), Embeddings()).search(["query"])
    assert [c["name"] for c in result.candidates] == ["at"]


def test_index_cursor_only_advances_by_the_snapshot_it_embedded():
    catalog = registry("a")
    calls = []

    class Embeddings:
        def embed_documents(self, texts):
            calls.append(texts)
            if texts == ["a: a"]:
                catalog.register_many(registry("b").registrations())
            return [[1.0] for _ in texts]

    search = ToolSearch(catalog, Embeddings())
    assert [c["name"] for c in search.search(["q"])[0].candidates] == ["a"]
    assert [c["name"] for c in search.search(["q"])[0].candidates] == ["a", "b"]
    assert calls == [["a: a"], ["q"], ["b: b"], ["q"]]
