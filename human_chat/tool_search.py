"""Process-local semantic index over the business tools in one registry."""

from dataclasses import dataclass, field
from threading import Lock

import numpy as np
from langchain_core.embeddings import Embeddings

from human_chat.tool_provider import ToolRegistry


BASE_TOOL_NAMES = {"ask_user", "search_tools"}


@dataclass
class SearchResult:
    query: str
    candidates: list[dict[str, str]] = field(default_factory=list)
    partial_coverage: bool = False
    error: str = ""


class ToolSearch:
    def __init__(self, registry: ToolRegistry, embeddings: Embeddings):
        self.registry = registry
        self._embeddings = embeddings
        self._missing: list[str] | None = None
        self._names: tuple[str, ...] = ()
        self._matrix = np.empty((0, 0), dtype=np.float32)
        self._lock = Lock()

    def _vectors(self, texts: list[str]) -> list:
        try:
            rows = self._embeddings.embed_documents(texts)
        except Exception:
            # The client raises for the whole batch; there are no identifiable rows.
            return [None] * len(texts)
        return rows if len(rows) == len(texts) else [None] * len(texts)

    @staticmethod
    def _unit(row, dimension: int):
        if row is None:
            return None
        try:
            vector = np.asarray(row, dtype=np.float32)
        except (ValueError, TypeError):
            return None
        if vector.ndim != 1 or not vector.size or (dimension and dimension != vector.size):
            return None
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 and np.isfinite(norm) else None

    def _index(self):
        with self._lock:
            if self._missing is None:
                self._missing = [t.name for t in self.registry.registrations() if t.name not in BASE_TOOL_NAMES]
            if self._missing:
                rows = self._vectors([f"{n}: {self.registry.get_registration(n).description}" for n in self._missing])
                names, vectors, missing = [], [], []
                dim = self._matrix.shape[1]
                for name, row in zip(self._missing, rows, strict=True):
                    unit = self._unit(row, dim)
                    if unit is None:
                        missing.append(name)
                    else:
                        dim = unit.size
                        names.append(name)
                        vectors.append(unit)
                if vectors:
                    added = np.stack(vectors)
                    self._matrix = np.vstack((self._matrix, added)) if self._names else added
                    self._names += tuple(names)
                self._missing = missing
            return self._names, self._matrix, bool(self._missing)

    def search(self, queries: list[str]) -> list[SearchResult]:
        names, matrix, partial = self._index()
        results = [SearchResult(q, partial_coverage=partial) for q in queries]
        if not names:
            if partial:
                for result in results:
                    result.error = "工具索引暂不可用，能力未确认。"
            return results
        for result, row in zip(results, self._vectors(queries), strict=True):
            unit = self._unit(row, matrix.shape[1])
            if unit is None:
                result.error = "查询向量不可用，能力未确认。"
                continue
            scores = matrix @ unit
            eligible = np.flatnonzero(scores >= 0.30)
            for i in eligible[np.argsort(-scores[eligible], kind="stable")[:3]]:
                registration = self.registry.get_registration(names[i])
                # Index the whole description, but a candidate is not the tool schema.
                summary = (registration.description or "").partition("\n")[0]
                result.candidates.append({"name": registration.name, "description": summary[:240]})
        return results
