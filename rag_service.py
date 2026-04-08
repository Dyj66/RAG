import os
from typing import Any

from pydantic import BaseModel, Field

import step_1_config as cfg
import step_2_cache as cache_mod
import step_3_docs as docs_mod
import step_4_indexing as index_mod
import step_5_retrieval as retrieval_mod
import step_6_rerank_prompt_llm as rag_mod


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")


class SearchRequest(BaseModel):
    query: str = Field(..., description="用户问题")
    top_k: int | None = Field(default=None, description="返回结果数量")
    threshold: float | None = Field(default=None, description="向量检索阈值")
    use_rerank: bool | None = Field(default=None, description="是否开启 rerank")
    use_hybrid: bool | None = Field(default=None, description="是否开启 hybrid 检索")
    task_type: str = Field(default="qa", description="任务类型")
    history: list[dict[str, Any]] = Field(default_factory=list, description="预留给多轮对话")


class ChatRequest(SearchRequest):
    temperature: float | None = Field(default=None, description="预留给后续 LLM 参数扩展")


class RagService:
    """RAG 核心服务层。

    说明：
    - 只负责初始化、检索、问答、重载、健康检查
    - 不负责 CLI / HTTP / Agent 的输入输出形式
    - app.py / app_api.py / app_agent.py 都只依赖这一层
    """

    def __init__(self):
        self.embedding_model = None
        self.knowledge_base = None
        self.faiss_index = None
        self.bm25_index = None
        self.documents = []
        self.initialized = False

    def debug_print(self, title: str, content: Any):
        if cfg.runtime_config["debug"]:
            print(f"\n[DEBUG] {title}")
            print(content)

    def initialize(self, force_rebuild: bool = False):
        print("=== 初始化 RAG 系统 ===")
        cache_dir = cache_mod.ensure_cache_dir(BASE_DIR, cfg.CACHE_DIR)

        self.documents = docs_mod.load_documents(DOCS_DIR)
        if not self.documents:
            raise RuntimeError("没有读取到任何文档，请检查 docs 文件夹。")

        self.embedding_model = index_mod.load_embedding_model(cfg.EMBEDDING_MODEL_NAME)

        if force_rebuild:
            print("\n检测到 force_rebuild=True，准备强制重建...")
            cache_mod.clear_cache(cache_dir)

        if cache_mod.cache_exists(
            cache_dir,
            cfg.KB_CACHE_FILE,
            cfg.EMBEDDING_CACHE_FILE,
            cfg.FAISS_INDEX_FILE,
        ):
            print("\n检测到本地缓存，正在直接加载...")
            self.knowledge_base = cache_mod.load_knowledge_base_cache(cache_dir, cfg.KB_CACHE_FILE)
            _ = cache_mod.load_embeddings(cache_dir, cfg.EMBEDDING_CACHE_FILE)
            self.faiss_index = cache_mod.load_faiss_index(cache_dir, cfg.FAISS_INDEX_FILE)
            print("缓存加载完成。")
        else:
            print("\n未检测到缓存，开始构建知识库与索引...")
            self.knowledge_base = docs_mod.build_knowledge_base(
                self.documents,
                chunk_size=cfg.CHUNK_SIZE,
                overlap=cfg.CHUNK_OVERLAP,
                separators=cfg.SEPARATORS,
            )
            self.faiss_index, embeddings = index_mod.build_faiss_index(
                self.knowledge_base,
                self.embedding_model,
            )
            cache_mod.save_knowledge_base(self.knowledge_base, cache_dir, cfg.KB_CACHE_FILE)
            cache_mod.save_embeddings(embeddings, cache_dir, cfg.EMBEDDING_CACHE_FILE)
            cache_mod.save_faiss_index(self.faiss_index, cache_dir, cfg.FAISS_INDEX_FILE)
            print("缓存保存完成。")

        self.bm25_index = index_mod.build_bm25_index(self.knowledge_base)
        self.initialized = True

        print(f"\n已加载文档数: {len(self.documents)}")
        print(f"知识库 chunk 数量: {len(self.knowledge_base)}")

    def ensure_ready(self):
        if not self.initialized:
            self.initialize(force_rebuild=False)

    def health(self) -> dict[str, Any]:
        self.ensure_ready()
        return {
            "status": "ok",
            "model": cfg.MODEL_NAME,
            "embedding_model": cfg.EMBEDDING_MODEL_NAME,
            "doc_count": len(self.documents or []),
            "kb_size": len(self.knowledge_base or []),
            "initialized": self.initialized,
        }

    def reload(self) -> dict[str, Any]:
        self.initialize(force_rebuild=True)
        return {"status": "ok", "message": "rebuild completed"}

    def _resolve_top_k(self, top_k: int | None) -> int:
        final_top_k = top_k or cfg.runtime_config["top_k"]
        if final_top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        return final_top_k

    def _retrieve(
        self,
        question: str,
        top_k: int,
        threshold: float,
        use_rerank: bool,
        use_hybrid: bool,
    ) -> list[dict[str, Any]]:
        self.ensure_ready()

        if use_hybrid:
            vector_recall_k = max(cfg.runtime_config["vector_recall_k"], top_k)
            bm25_recall_k = max(cfg.runtime_config["bm25_recall_k"], top_k)
            retrieval_outputs = retrieval_mod.hybrid_retrieve(
                question=question,
                kb=self.knowledge_base,
                model=self.embedding_model,
                index=self.faiss_index,
                bm25_data=self.bm25_index,
                bm25_retrieve=index_mod.bm25_retrieve,
                vector_top_k=vector_recall_k,
                bm25_top_k=bm25_recall_k,
                vector_score_threshold=threshold,
                hybrid_vector_weight=cfg.HYBRID_VECTOR_WEIGHT,
                hybrid_bm25_weight=cfg.HYBRID_BM25_WEIGHT,
                debug_print=self.debug_print,
            )
            retrieved_chunks = retrieval_outputs["merged_results"]
        else:
            recall_k = max(cfg.runtime_config["recall_k"], top_k)
            vector_results = retrieval_mod.vector_retrieve(
                question=question,
                kb=self.knowledge_base,
                model=self.embedding_model,
                index=self.faiss_index,
                top_k=recall_k,
                score_threshold=threshold,
                debug_print=self.debug_print,
            )
            retrieved_chunks = []
            for item in vector_results:
                new_item = item.copy()
                new_item["base_score"] = float(item["vector_score"])
                new_item["vector_score_norm"] = float(item["vector_score"])
                new_item["bm25_score"] = 0.0
                new_item["bm25_score_norm"] = 0.0
                retrieved_chunks.append(new_item)

        if use_rerank and retrieved_chunks:
            retrieved_chunks = rag_mod.lightweight_rerank(
                question=question,
                retrieved_chunks=retrieved_chunks,
                tokenize_for_bm25=index_mod.tokenize_for_bm25,
                normalize_text=index_mod.normalize_text,
                alpha=cfg.RERANK_ALPHA,
                beta=cfg.RERANK_BETA,
                gamma=cfg.RERANK_GAMMA,
            )

        return retrieved_chunks[:top_k]

    def search(self, req: SearchRequest) -> dict[str, Any]:
        query = req.query.strip()
        if not query:
            raise ValueError("query 不能为空")

        top_k = self._resolve_top_k(req.top_k)
        threshold = req.threshold if req.threshold is not None else cfg.runtime_config["threshold"]
        use_rerank = req.use_rerank if req.use_rerank is not None else cfg.runtime_config["rerank"]
        use_hybrid = req.use_hybrid if req.use_hybrid is not None else cfg.runtime_config["hybrid"]

        chunks = self._retrieve(query, top_k, threshold, use_rerank, use_hybrid)
        sources = rag_mod.format_references(chunks)

        return {
            "query": query,
            "task_type": req.task_type,
            "top_k": top_k,
            "threshold": threshold,
            "use_rerank": use_rerank,
            "use_hybrid": use_hybrid,
            "count": len(chunks),
            "results": chunks,
            "sources": sources,
        }

    def chat(self, req: ChatRequest) -> dict[str, Any]:
        search_result = self.search(req)
        chunks = search_result["results"]
        if not chunks:
            return {
                "query": req.query,
                "task_type": req.task_type,
                "answer": "没有找到足够相关的内容。",
                "sources": [],
                "results": [],
                "confidence": 0.0,
            }

        prompt = rag_mod.build_prompt(req.query.strip(), chunks)
        answer = rag_mod.call_ollama(prompt, cfg.OLLAMA_URL, cfg.MODEL_NAME)

        confidence = 0.0
        for key in ["rerank_score", "base_score", "vector_score"]:
            vals = [float(item.get(key, 0.0)) for item in chunks]
            if any(v > 0 for v in vals):
                confidence = round(sum(vals) / len(vals), 4)
                break

        return {
            "query": req.query.strip(),
            "task_type": req.task_type,
            "answer": answer,
            "sources": search_result["sources"],
            "results": chunks,
            "confidence": confidence,
        }


service = RagService()
