import numpy as np
from sentence_transformers import SentenceTransformer


def vector_retrieve(
    question: str,
    kb: list[dict],
    model: SentenceTransformer,
    index,
    top_k: int,
    score_threshold: float,
    debug_print,
) -> list[dict]:
    """
    根据用户问题执行向量检索
    """
    query_embedding = model.encode([question], normalize_embeddings=True)
    query_embedding = np.array(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, top_k)

    debug_print("原始向量检索 scores", scores)
    debug_print("原始向量检索 indices", indices)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        if score < score_threshold:
            continue

        item = kb[idx]
        results.append(
            {
                "id": item["id"],
                "source": item["source"],
                "text": item["text"],
                "vector_score": float(score),
                "retrieval_source": "faiss",
            }
        )

    return results


def min_max_normalize(scores: list[float]) -> list[float]:
    """
    把一组分数归一化到 0~1
    """
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if abs(max_score - min_score) < 1e-12:
        return [1.0 for _ in scores]

    return [(s - min_score) / (max_score - min_score) for s in scores]


def merge_retrieval_results(
    vector_results: list[dict],
    bm25_results: list[dict],
    hybrid_vector_weight: float,
    hybrid_bm25_weight: float,
) -> list[dict]:
    """
    合并 FAISS 和 BM25 检索结果，按 chunk id 去重，并生成统一基础分数
    """
    merged = {}

    vector_scores = [item["vector_score"] for item in vector_results]
    vector_scores_norm = min_max_normalize(vector_scores)

    for item, norm_score in zip(vector_results, vector_scores_norm):
        chunk_id = item["id"]
        merged[chunk_id] = {
            "id": item["id"],
            "source": item["source"],
            "text": item["text"],
            "vector_score": float(item["vector_score"]),
            "vector_score_norm": float(norm_score),
            "bm25_score": 0.0,
            "bm25_score_norm": 0.0,
            "retrieval_source": "faiss",
        }

    bm25_scores = [item["bm25_score"] for item in bm25_results]
    bm25_scores_norm = min_max_normalize(bm25_scores)

    for item, norm_score in zip(bm25_results, bm25_scores_norm):
        chunk_id = item["id"]

        if chunk_id not in merged:
            merged[chunk_id] = {
                "id": item["id"],
                "source": item["source"],
                "text": item["text"],
                "vector_score": 0.0,
                "vector_score_norm": 0.0,
                "bm25_score": float(item["bm25_score"]),
                "bm25_score_norm": float(norm_score),
                "retrieval_source": "bm25",
            }
        else:
            merged[chunk_id]["bm25_score"] = float(item["bm25_score"])
            merged[chunk_id]["bm25_score_norm"] = float(norm_score)
            merged[chunk_id]["retrieval_source"] = "faiss+bm25"

    merged_results = []
    for item in merged.values():
        base_score = (
            hybrid_vector_weight * item["vector_score_norm"]
            + hybrid_bm25_weight * item["bm25_score_norm"]
        )
        item["base_score"] = float(base_score)
        merged_results.append(item)

    merged_results.sort(key=lambda x: x["base_score"], reverse=True)
    return merged_results


def hybrid_retrieve(
    question: str,
    kb: list[dict],
    model: SentenceTransformer,
    index,
    bm25_data: dict,
    bm25_retrieve,
    vector_top_k: int,
    bm25_top_k: int,
    vector_score_threshold: float,
    hybrid_vector_weight: float,
    hybrid_bm25_weight: float,
    debug_print,
) -> dict:
    """
    执行 hybrid 检索：
    - FAISS 向量召回
    - BM25 关键词召回
    - 合并候选
    """
    vector_results = vector_retrieve(
        question=question,
        kb=kb,
        model=model,
        index=index,
        top_k=vector_top_k,
        score_threshold=vector_score_threshold,
        debug_print=debug_print,
    )

    bm25_results = bm25_retrieve(
        question=question,
        kb=kb,
        bm25_data=bm25_data,
        top_k=bm25_top_k,
    )

    merged_results = merge_retrieval_results(
        vector_results,
        bm25_results,
        hybrid_vector_weight,
        hybrid_bm25_weight,
    )

    return {
        "vector_results": vector_results,
        "bm25_results": bm25_results,
        "merged_results": merged_results,
    }
