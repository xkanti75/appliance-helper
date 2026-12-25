"""Pinecone indexes and search.

Every chunk is stored twice under the same id: in a dense index for semantic search and
in a sparse index for keyword search. Hybrid search merges the two rankings.
"""

import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from langchain_core.documents import Document
from langchain_pinecone import (
    PineconeEmbeddings,
    PineconeSparseEmbeddings,
    PineconeSparseVectorStore,
    PineconeVectorStore,
)
from pinecone import Pinecone, ServerlessSpec

from .config import (
    EMBED_DIMENSION,
    EMBED_MODEL,
    INDEX_NAME,
    NAMESPACE,
    SPARSE_INDEX_NAME,
    SPARSE_MODEL,
    TOP_K,
)

Mode = Literal["hybrid", "semantic", "keyword"]

CANDIDATES = 20  # results taken from each index before merging
RRF_K = 60  # the usual constant; a higher value flattens the difference between ranks
KEEP_TOP = 2  # best results of the first ranking (semantic) that always survive merging


def _client() -> Pinecone:
    if not os.environ.get("PINECONE_API_KEY"):
        raise RuntimeError("PINECONE_API_KEY is not set. Add it to .env (see .env.example).")
    return Pinecone()


def ensure_index() -> None:
    client = _client()
    spec = ServerlessSpec(cloud="aws", region="us-east-1")
    if not client.has_index(INDEX_NAME):
        client.create_index(name=INDEX_NAME, dimension=EMBED_DIMENSION, metric="cosine", spec=spec)
    if not client.has_index(SPARSE_INDEX_NAME):
        client.create_index(
            name=SPARSE_INDEX_NAME, vector_type="sparse", metric="dotproduct", spec=spec
        )


def merge_rankings(rankings: list[list[Document]], k: int) -> list[Document]:
    """Reciprocal rank fusion: score by position, because the two indexes' scores aren't comparable.

    Fusion favors chunks that are in both rankings. When a question shares no words with the manual
    ("droplets" for condensation), that can push out the best semantic match, so the top KEEP_TOP
    of the first ranking always stay.

    Each result's metadata gets its place in every ranking (None if absent) and its score, so the
    app can show how it was ranked.
    """
    scores: dict[str, float] = defaultdict(float)
    documents = {}
    places: dict[str, list[int | None]] = defaultdict(lambda: [None] * len(rankings))
    for n, ranking in enumerate(rankings):
        for rank, document in enumerate(ranking, 1):
            places[document.id][n] = rank
            scores[document.id] += 1 / (RRF_K + rank)
            documents.setdefault(document.id, document)
    best = sorted(scores, key=scores.__getitem__, reverse=True)
    kept = {d.id for d in rankings[0][: min(KEEP_TOP, k)]}
    others = [i for i in best if i not in kept][: k - len(kept)]
    chosen = kept.union(others)
    return [
        documents[i].model_copy(
            update={"metadata": documents[i].metadata | {"places": places[i], "score": scores[i]}}
        )
        for i in best
        if i in chosen
    ]


class HybridStore:
    def __init__(self, dense, sparse):
        self.dense, self.sparse = dense, sparse

    def similarity_search(
        self, query: str, k: int, filter: dict, *, keywords: str = "", mode: Mode = "hybrid"
    ) -> list[Document]:
        """keywords: the exact terms in the query, such as error codes.

        They replace the full query in the keyword index. Words like "LG washer" are in every
        chunk's heading and would otherwise count for more than the code itself.
        """
        searches = []
        if mode != "keyword":
            searches.append((self.dense, query))
        terms = keywords if re.search(r"\w", keywords) else query
        # Pinecone rejects a keyword query without any words, such as "???".
        if mode != "semantic" and re.search(r"\w", terms):
            searches.append((self.sparse, terms))
        if not searches:
            return []
        with ThreadPoolExecutor(2) as pool:
            rankings = pool.map(
                lambda s: s[0].similarity_search(s[1], k=CANDIDATES, filter=filter), searches
            )
            return merge_rankings(list(rankings), k)


def open_store() -> HybridStore:
    client = _client()
    return HybridStore(
        PineconeVectorStore(
            index=client.Index(INDEX_NAME),
            embedding=PineconeEmbeddings(model=EMBED_MODEL),
            namespace=NAMESPACE,
        ),
        PineconeSparseVectorStore(
            index=client.Index(SPARSE_INDEX_NAME),
            # The default limit of 512 tokens would cut off the end of long tables.
            embedding=PineconeSparseEmbeddings(
                model=SPARSE_MODEL,
                document_params={
                    "input_type": "passage",
                    "truncate": "END",
                    "max_tokens_per_sequence": 2048,
                },
            ),
            namespace=NAMESPACE,
        ),
    )


def sync_manual(manual_id: str, docs: list[Document]) -> tuple[int, int]:
    """Upsert this manual's chunks and delete ones that no longer exist, in both indexes."""
    store = open_store()
    ids = [d.id for d in docs]
    stale: set[str] = set()
    for part in (store.dense, store.sparse):
        part.add_documents(docs, ids=ids)
        index = part.index
        existing = {i for batch in index.list(prefix=f"{manual_id}#", namespace=NAMESPACE) for i in batch}
        old = sorted(existing - set(ids))
        for start in range(0, len(old), 500):
            index.delete(ids=old[start : start + 500], namespace=NAMESPACE)
        stale |= set(old)
    return len(ids), len(stale)


def search(
    store, query: str, manual_ids: list[str], k: int = TOP_K, **options
) -> list[Document]:
    return store.similarity_search(query, k=k, filter={"manual_id": {"$in": manual_ids}}, **options)
