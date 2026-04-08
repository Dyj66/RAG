import json
import re

import requests


def simple_tokenize(text: str, tokenize_for_bm25) -> list[str]:
    """
    用于 rerank 的轻量 tokenize
    """
    return tokenize_for_bm25(text)


def compute_overlap_score(question: str, chunk_text: str, tokenize_for_bm25) -> tuple[float, dict]:
    """
    计算 query 和 chunk 的 token 重叠覆盖率
    """
    q_tokens = simple_tokenize(question, tokenize_for_bm25)
    c_tokens = simple_tokenize(chunk_text, tokenize_for_bm25)

    q_set = set(q_tokens)
    c_set = set(c_tokens)

    if not q_set:
        return 0.0, {
            "q_tokens": [],
            "c_tokens_sample": c_tokens[:30],
            "overlap_tokens": [],
            "coverage": 0.0,
        }

    overlap_tokens = q_set.intersection(c_set)
    coverage = len(overlap_tokens) / len(q_set)

    return coverage, {
        "q_tokens": q_tokens,
        "c_tokens_sample": c_tokens[:30],
        "overlap_tokens": sorted(list(overlap_tokens)),
        "coverage": coverage,
    }


def compute_substring_bonus(question: str, chunk_text: str, normalize_text) -> float:
    """
    连续短片段命中奖励
    """
    q = normalize_text(question)
    c = normalize_text(chunk_text)

    if not q or not c:
        return 0.0

    if q in c:
        return 1.0

    patterns = []
    patterns.extend(re.findall(r"[a-zA-Z0-9_]{2,}", q))
    patterns.extend(re.findall(r"[\u4e00-\u9fff]{2,}", q))

    hit_count = 0
    checked = 0

    for p in patterns:
        checked += 1
        if p in c:
            hit_count += 1

    if checked == 0:
        return 0.0

    return hit_count / checked


def lightweight_rerank(
    question: str,
    retrieved_chunks: list[dict],
    tokenize_for_bm25,
    normalize_text,
    alpha: float,
    beta: float,
    gamma: float,
) -> list[dict]:
    """
    轻量 rerank：
    rerank_score =
        alpha * base_score
      + beta  * overlap_score
      + gamma * substring_bonus
    """
    if not retrieved_chunks:
        return []

    reranked_chunks = []

    for item in retrieved_chunks:
        if "base_score" in item:
            base_score = float(item["base_score"])
        elif "vector_score" in item:
            base_score = float(item["vector_score"])
        else:
            base_score = 0.0

        overlap_score, overlap_detail = compute_overlap_score(
            question,
            item["text"],
            tokenize_for_bm25,
        )
        substring_bonus = compute_substring_bonus(
            question,
            item["text"],
            normalize_text,
        )

        rerank_score = alpha * base_score + beta * overlap_score + gamma * substring_bonus

        new_item = item.copy()
        new_item["overlap_score"] = float(overlap_score)
        new_item["substring_bonus"] = float(substring_bonus)
        new_item["rerank_score"] = float(rerank_score)
        new_item["rerank_detail"] = overlap_detail

        reranked_chunks.append(new_item)

    reranked_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked_chunks


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    """
    根据检索结果构造 prompt
    """
    context_text = "\n".join([item["text"] for item in context_chunks])

    prompt = f"""你是一个知识库问答助手，请严格依据提供的上下文回答问题。
如果上下文中没有足够信息，就明确回答：根据当前知识库内容无法准确回答。
不要编造，不要补充上下文之外的知识。

上下文：
{context_text}

用户问题：
{question}

回答：
"""
    return prompt


def format_references(retrieved_chunks: list[dict]) -> list[str]:
    """
    把检索结果整理成引用来源列表
    """
    refs = []
    seen = set()

    for item in retrieved_chunks:
        ref = f'Chunk#{item["id"]} | {item["source"]}'
        if ref not in seen:
            refs.append(ref)
            seen.add(ref)

    return refs


def call_ollama(prompt: str, ollama_url: str, model_name: str) -> str:
    """
    调用本地 Ollama 模型，处理流式返回
    """
    response = requests.post(
        ollama_url,
        json={"model": model_name, "prompt": prompt},
        stream=True,
        timeout=120,
    )

    response.raise_for_status()

    result = ""
    for line in response.iter_lines():
        if line:
            obj = json.loads(line.decode("utf-8"))
            if "response" in obj:
                result += obj["response"]

    return result.strip()
