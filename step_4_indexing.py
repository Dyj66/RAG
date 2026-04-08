import math
import re
from collections import Counter, defaultdict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str) -> SentenceTransformer:
    """
    加载 embedding 模型
    """
    print(f"\n正在加载 embedding 模型: {model_name}")
    model = SentenceTransformer(model_name)
    print("embedding 模型加载完成。")
    return model


def build_faiss_index(kb: list[dict], model: SentenceTransformer):
    """
    构建 FAISS 索引
    """
    texts = [item["text"] for item in kb]

    print("\n正在生成知识库向量，请稍候...")
    embeddings = model.encode(texts, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print(f"FAISS 索引建立完成，向量数量: {index.ntotal}，向量维度: {dimension}")
    return index, embeddings


def normalize_text(text: str) -> str:
    """
    做一个轻量归一化：
    - 转小写
    - 去掉多余空白
    """
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_for_bm25(text: str) -> list[str]:
    """
    轻量 token 化：
    1. 英文/数字连续串
    2. 中文单字
    """
    text = normalize_text(text)

    word_tokens = re.findall(r"[a-zA-Z0-9_]+", text)
    char_tokens = re.findall(r"[\u4e00-\u9fff]", text)

    return word_tokens + char_tokens


def build_bm25_index(kb: list[dict], k1: float = 1.5, b: float = 0.75) -> dict:
    """
    构建轻量 BM25 索引
    """
    tokenized_docs = []
    doc_len_list = []
    doc_freq = defaultdict(int)

    for item in kb:
        tokens = tokenize_for_bm25(item["text"])
        tokenized_docs.append(tokens)
        doc_len_list.append(len(tokens))

        unique_tokens = set(tokens)
        for token in unique_tokens:
            doc_freq[token] += 1

    num_docs = len(tokenized_docs)
    avg_doc_len = sum(doc_len_list) / num_docs if num_docs > 0 else 0.0

    index = {
        "tokenized_docs": tokenized_docs,
        "doc_len_list": doc_len_list,
        "doc_freq": dict(doc_freq),
        "num_docs": num_docs,
        "avg_doc_len": avg_doc_len,
        "k1": k1,
        "b": b,
    }

    print(f"BM25 索引建立完成，文档数量: {num_docs}，平均长度: {avg_doc_len:.2f}")
    return index


def bm25_score_query_to_doc(query_tokens: list[str], doc_tokens: list[str], bm25_data: dict) -> float:
    """
    计算 query 对某个 doc 的 BM25 分数
    """
    if not query_tokens or not doc_tokens:
        return 0.0

    k1 = bm25_data["k1"]
    b = bm25_data["b"]
    num_docs = bm25_data["num_docs"]
    avg_doc_len = bm25_data["avg_doc_len"]
    doc_freq = bm25_data["doc_freq"]

    doc_len = len(doc_tokens)
    tf_counter = Counter(doc_tokens)

    score = 0.0

    for token in query_tokens:
        if token not in tf_counter:
            continue

        tf = tf_counter[token]
        df = doc_freq.get(token, 0)

        idf = math.log(1 + (num_docs - df + 0.5) / (df + 0.5))

        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_len / avg_doc_len if avg_doc_len > 0 else 0))

        score += idf * (numerator / denominator)

    return score


def bm25_retrieve(question: str, kb: list[dict], bm25_data: dict, top_k: int) -> list[dict]:
    """
    BM25 关键词检索
    """
    query_tokens = tokenize_for_bm25(question)
    tokenized_docs = bm25_data["tokenized_docs"]

    scored_results = []

    for i, doc_tokens in enumerate(tokenized_docs):
        score = bm25_score_query_to_doc(query_tokens, doc_tokens, bm25_data)
        if score <= 0:
            continue

        item = kb[i]
        scored_results.append(
            {
                "id": item["id"],
                "source": item["source"],
                "text": item["text"],
                "bm25_score": float(score),
                "retrieval_source": "bm25",
            }
        )

    scored_results.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored_results[:top_k]
