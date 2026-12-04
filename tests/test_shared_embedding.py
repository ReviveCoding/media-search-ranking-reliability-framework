import numpy as np
import pandas as pd

from media_search_reliability.pipeline import _build_candidate_table
from media_search_reliability.retrieval.bm25_retriever import BM25Retriever
from media_search_reliability.retrieval.dense_retriever import DenseRetriever
from media_search_reliability.retrieval.hybrid_retriever import HybridRetriever


def test_distinct_ann_results_reuse_the_exact_query_embedding(monkeypatch):
    dense = DenseRetriever.__new__(DenseRetriever)
    dense.doc_ids = [1, 2, 3]
    dense.embeddings = np.array([[3.0], [2.0], [1.0]])
    calls = []

    def encode(queries):
        calls.append(queries)
        return np.array([[1.0]])

    monkeypatch.setattr(dense, "encode_queries", encode)
    bm = BM25Retriever.__new__(BM25Retriever)
    monkeypatch.setattr(bm, "search", lambda query, k: [(1, 1.0), (2, 0.5)])
    class Index:
        def search(self, embedded, top_k):
            np.testing.assert_array_equal(embedded, [[1.0]])
            return [[(3, 5.0)]]
    hybrid = HybridRetriever(bm, dense, alpha=0.0, vector_index=Index())
    queries = pd.DataFrame({"query": ["q"], "query_id": [1]})
    rows = _build_candidate_table(queries, pd.DataFrame(), bm, dense, hybrid, 1)
    assert calls == [["q"]]
    assert set(rows.movie_id) == {1, 3}
