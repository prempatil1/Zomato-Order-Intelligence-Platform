"""Local policy corpus and normalized MiniLM retrieval with a persistent cosine index."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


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
