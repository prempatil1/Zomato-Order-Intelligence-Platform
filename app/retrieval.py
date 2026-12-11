"""Local policy corpus and normalized MiniLM retrieval with a persistent cosine index."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder, SentenceTransformer


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STORE = Path("chroma_store")
COLLECTION = "zomato_help_center_minilm"
DIMENSION = 384
CHUNK_SIZE = 300


@dataclass(frozen=True)
class Policy:
    doc_id: str
    text: str
    category: str

    @property
    def indexed(self) -> str:
        return f"{self.doc_id}: {self.text}"


def load_policies(path: Path = Path("data/help_center.json")) -> list[Policy]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(rows, list) and len(rows) == 18, "Expected 18 policies."
    policies = []
    for row in rows:
        match = re.fullmatch(r"ZPOL-([A-Z]{2})-[0-9]{2}", row["doc_id"])
        assert match and isinstance(row["text"], str) and row["text"].strip(), "Invalid policy ID or text."
        policies.append(Policy(row["doc_id"], row["text"], match[1]))
    assert len({p.doc_id for p in policies}) == len(rows), "Duplicate policy ID."
    return policies


def chunk_audit(policies: list[Policy]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=0, length_function=len)
    audit = []
    for name, strings in (("Policy text", [p.text for p in policies]), ("Indexed string", [p.indexed for p in policies])):
        chunks = [splitter.split_text(value) for value in strings]
        assert chunks == [[value] for value in strings], "Splitting changed, lost or duplicated policy content."
        audit.append({"Representation": name, "Longest (characters)": max(map(len, strings)),
                      "Total chunks": sum(map(len, chunks))})
    return audit


@lru_cache(maxsize=1)
def embedding_model() -> SentenceTransformer:
    model = SentenceTransformer(MODEL, device="cpu", local_files_only=True)
    assert model.get_embedding_dimension() == DIMENSION
    return model.eval()


def check_vectors(matrix: np.ndarray, count: int) -> np.ndarray:
    assert matrix.shape == (count, DIMENSION) and np.isfinite(matrix).all(), "Invalid embedding matrix."
    norms = np.linalg.norm(matrix, axis=1)
    np.testing.assert_allclose(norms, 1, rtol=0, atol=1e-6)
    return norms


def embed(texts: list[str]) -> np.ndarray:
    matrix = embedding_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                      show_progress_bar=False)
    check_vectors(matrix, len(texts))
    return matrix


def build_collection(policies: list[Policy], vectors: np.ndarray):
    """Refresh only the named collection and verify its persisted records by ID."""
    check_vectors(vectors, len(policies))
    client = chromadb.PersistentClient(path=str(STORE))
    collection = client.get_or_create_collection(COLLECTION, embedding_function=None,
                                                  configuration={"hnsw": {"space": "cosine"}})
    assert collection.configuration["hnsw"]["space"] == "cosine", "Existing collection has incompatible distance."
    ids = [p.doc_id for p in policies]
    collection.upsert(ids=ids, documents=[p.indexed for p in policies], embeddings=vectors,
                      metadatas=[{"category": p.category} for p in policies])
    stale = set(collection.get(include=[])["ids"]) - set(ids)
    if stale:
        collection.delete(ids=sorted(stale))

    collection = client.get_collection(COLLECTION, embedding_function=None)
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert collection.count() == len(stored["ids"]) == len(policies)
    assert set(stored["ids"]) == set(ids)
    positions = {doc_id: i for i, doc_id in enumerate(stored["ids"])}
    ordered = np.asarray(stored["embeddings"])[[positions[key] for key in ids]]
    check_vectors(ordered, len(policies))
    np.testing.assert_allclose(ordered, vectors, rtol=0, atol=1e-6)
    for p in policies:
        i = positions[p.doc_id]
        assert stored["documents"][i] == p.indexed and stored["metadatas"][i] == {"category": p.category}
    return collection


def dense_query(collection, question: str, k: int, category: str | None = None) -> list[dict]:
    """Rank documents by cosine distance, optionally restricting the search by policy category."""
    query = embed([question])
    result = collection.query(query_embeddings=query, n_results=k,
                              where={"category": category} if category is not None else None,
                              include=["documents", "metadatas", "distances", "embeddings"])
    hits = []
    for i, key in enumerate(result["ids"][0]):
        distance = float(result["distances"][0][i])
        similarity = 1 - distance
        metadata = result["metadatas"][0][i]
        assert category is None or metadata["category"] == category
        np.testing.assert_allclose(similarity, np.dot(query[0], result["embeddings"][0][i]), rtol=0, atol=1e-5)
        hits.append({"Rank": i + 1, "Document ID": key, "Category": metadata["category"],
                     "Indexed text": result["documents"][0][i], "Cosine distance": distance,
                     "Cosine similarity": similarity})
    return hits


CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
METHODS = ("dense", "BM25", "hybrid", "cross-encoder")


@dataclass(frozen=True)
class Hit:
    doc_id: str
    text: str
    rank: int
    score: float


def ranked(candidates: list[tuple[str, str, float]]) -> list[Hit]:
    """Order full-precision scores, breaking ties by ascending policy ID."""
    assert len({key for key, _, _ in candidates}) == len(candidates)
    assert all(math.isfinite(score) for _, _, score in candidates)
    ordered = sorted(candidates, key=lambda row: (-row[2], row[0]))[:10]
    return [Hit(key, text, rank, float(score)) for rank, (key, text, score) in enumerate(ordered, 1)]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Cache document lengths, term counts and nonnegative IDF on the indexed strings."""

    def __init__(self, policies: list[Policy]):
        self.documents = []
        frequency = Counter()
        for policy in policies:
            tokens = tokenize(policy.indexed)
            counts = Counter(tokens)
            frequency.update(counts.keys())
            self.documents.append((policy, counts, len(tokens)))
        n = len(policies)
        self.avg_length = sum(length for _, _, length in self.documents) / n
        self.idf = {term: math.log1p((n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def query(self, question: str) -> list[Hit]:
        tokens = tokenize(question)
        candidates = []
        for policy, counts, length in self.documents:
            normalizer = 1.5 * (0.25 + 0.75 * length / self.avg_length)
            score = sum(self.idf[t] * counts[t] * 2.5 / (counts[t] + normalizer)
                        for t in tokens if counts[t])
            if score > 0:
                candidates.append((policy.doc_id, policy.indexed, score))
        return ranked(candidates)


def fuse(dense: list[Hit], lexical: list[Hit]) -> list[Hit]:
    scores = Counter()
    texts = {}
    for hits in (dense, lexical):
        for rank, hit in enumerate(hits[:10], 1):
            assert hit.rank == rank
            scores[hit.doc_id] += 1 / (60 + rank)
            texts[hit.doc_id] = hit.text
    return ranked([(key, texts[key], score) for key, score in scores.items()])


@lru_cache(maxsize=1)
def cross_encoder() -> CrossEncoder:
    return CrossEncoder(CROSS_MODEL, device="cpu", local_files_only=True).eval()


def reorder_candidates(candidates: list[Hit], scores: np.ndarray) -> list[Hit]:
    assert scores.shape == (len(candidates),) and len(candidates) <= 10
    hits = ranked([(h.doc_id, h.text, score) for h, score in zip(candidates, scores)])
    assert {h.doc_id for h in hits} == {h.doc_id for h in candidates}
    return hits


def rerank(question: str, candidates: list[Hit]) -> list[Hit]:
    if not candidates:
        return []
    assert len(candidates) <= 10
    pairs = [(question, hit.text) for hit in candidates]
    scores = cross_encoder().predict(pairs, show_progress_bar=False, convert_to_numpy=True,
                                     activation_fn=torch.nn.Identity(), apply_softmax=False)
    return reorder_candidates(candidates, np.asarray(scores))


def open_verified_collection(policies: list[Policy]):
    """Validate the existing Task 2 store without computing document embeddings."""
    try:
        if not (STORE / "chroma.sqlite3").is_file():
            raise FileNotFoundError(STORE)
        collection = chromadb.PersistentClient(path=str(STORE)).get_collection(COLLECTION, embedding_function=None)
        assert collection.configuration["hnsw"]["space"] == "cosine"
        records = collection.get(include=["documents", "metadatas", "embeddings"])
        assert collection.count() == len(records["ids"]) == len(policies)
        expected = {p.doc_id: p for p in policies}
        assert set(records["ids"]) == expected.keys()
        check_vectors(np.asarray(records["embeddings"]), len(policies))
        for i, key in enumerate(records["ids"]):
            assert records["documents"][i] == expected[key].indexed
            assert records["metadatas"][i] == {"category": expected[key].category}
        return collection
    except Exception as exc:
        raise RuntimeError("Policy index unavailable or inconsistent. Run python -m scripts.partD_build_index") from exc


def retrieve(question: str, collection, bm25: BM25, method: str = "all") -> dict[str, list[Hit]]:
    """Compute shared rankings once, or only the inputs needed for a named strategy."""
    if method not in (*METHODS, "all"):
        raise ValueError(f"Unknown retrieval method: {method}")
    if method == "BM25":
        return {method: bm25.query(question)}
    dense = ranked([(r["Document ID"], r["Indexed text"], r["Cosine similarity"])
                    for r in dense_query(collection, question, 10)])
    assert len(dense) == 10
    if method == "dense":
        return {method: dense}
    lexical = bm25.query(question)
    hybrid = fuse(dense, lexical)
    if method == "hybrid":
        return {method: hybrid}
    cross = rerank(question, hybrid)
    if method == "cross-encoder":
        return {method: cross}
    return dict(zip(METHODS, (dense, lexical, hybrid, cross)))
