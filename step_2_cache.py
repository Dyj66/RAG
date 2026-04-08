import json
import os
import shutil

import faiss
import numpy as np


def ensure_cache_dir(base_dir: str, cache_dir_name: str) -> str:
    """
    确保 cache 目录存在
    """
    cache_dir = os.path.join(base_dir, cache_dir_name)
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def cache_exists(cache_dir: str, kb_file: str, embedding_file: str, faiss_file: str) -> bool:
    """
    判断缓存文件是否完整存在
    """
    kb_path = os.path.join(cache_dir, kb_file)
    emb_path = os.path.join(cache_dir, embedding_file)
    index_path = os.path.join(cache_dir, faiss_file)

    return (
        os.path.exists(kb_path)
        and os.path.exists(emb_path)
        and os.path.exists(index_path)
    )


def clear_cache(cache_dir: str) -> None:
    """
    清空缓存目录
    """
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    print("缓存已清空。")


def save_knowledge_base(knowledge_base_data: list[dict], cache_dir: str, kb_file: str) -> None:
    """
    保存 knowledge_base 到本地 json
    """
    kb_path = os.path.join(cache_dir, kb_file)
    with open(kb_path, "w", encoding="utf-8") as f:
        json.dump(knowledge_base_data, f, ensure_ascii=False, indent=2)


def load_knowledge_base_cache(cache_dir: str, kb_file: str) -> list[dict]:
    """
    从本地 json 加载 knowledge_base
    """
    kb_path = os.path.join(cache_dir, kb_file)
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_embeddings(embeddings: np.ndarray, cache_dir: str, embedding_file: str) -> None:
    """
    保存 embedding 矩阵
    """
    emb_path = os.path.join(cache_dir, embedding_file)
    np.save(emb_path, embeddings)


def load_embeddings(cache_dir: str, embedding_file: str) -> np.ndarray:
    """
    加载 embedding 矩阵
    """
    emb_path = os.path.join(cache_dir, embedding_file)
    return np.load(emb_path)


def save_faiss_index(index, cache_dir: str, faiss_file: str) -> None:
    """
    保存 FAISS 索引
    """
    index_path = os.path.join(cache_dir, faiss_file)
    faiss.write_index(index, index_path)


def load_faiss_index(cache_dir: str, faiss_file: str):
    """
    加载 FAISS 索引
    """
    index_path = os.path.join(cache_dir, faiss_file)
    return faiss.read_index(index_path)
