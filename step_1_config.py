# 配置区（默认配置）

# Ollama 本地接口地址
OLLAMA_URL = "http://localhost:11434/api/generate"

# 本地已经跑通的模型名
MODEL_NAME = "gemma4:e2b"

# embedding 模型名
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# chunk 切分参数
CHUNK_SIZE = 120
CHUNK_OVERLAP = 30

# 默认检索参数
DEFAULT_TOP_K = 3
DEFAULT_VECTOR_SCORE_THRESHOLD = 0.55

# 默认 debug 开关
DEFAULT_DEBUG = True

# 自然切分优先边界
SEPARATORS = ["\n", "。", "！", "？", "；", ".", "!", "?", ";"]

# 缓存文件配置
CACHE_DIR = "cache"
KB_CACHE_FILE = "knowledge_base.json"
EMBEDDING_CACHE_FILE = "embeddings.npy"
FAISS_INDEX_FILE = "faiss.index"

# Hybrid 检索配置
DEFAULT_RERANK_ENABLED = True
DEFAULT_HYBRID_ENABLED = True
DEFAULT_VECTOR_RECALL_K = 8
DEFAULT_BM25_RECALL_K = 8
DEFAULT_RECALL_K = 8

# 轻量 rerank 配置（规则式）
RERANK_ALPHA = 0.60
RERANK_BETA = 0.30
RERANK_GAMMA = 0.10

# hybrid 合并时的基础分数组合权重
HYBRID_VECTOR_WEIGHT = 0.60
HYBRID_BM25_WEIGHT = 0.40

# 运行时配置（可动态修改）
runtime_config = {
    "top_k": DEFAULT_TOP_K,
    "threshold": DEFAULT_VECTOR_SCORE_THRESHOLD,
    "debug": DEFAULT_DEBUG,
    "rerank": DEFAULT_RERANK_ENABLED,
    "hybrid": DEFAULT_HYBRID_ENABLED,
    "recall_k": DEFAULT_RECALL_K,
    "vector_recall_k": DEFAULT_VECTOR_RECALL_K,
    "bm25_recall_k": DEFAULT_BM25_RECALL_K,
}


def show_config():
    """
    打印当前运行时配置
    """
    print("\n=== 当前配置 ===")
    print(f"top_k            = {runtime_config['top_k']}")
    print(f"threshold        = {runtime_config['threshold']}")
    print(f"debug            = {runtime_config['debug']}")
    print(f"rerank           = {runtime_config['rerank']}")
    print(f"hybrid           = {runtime_config['hybrid']}")
    print(f"recall_k         = {runtime_config['recall_k']}  (兼容项)")
    print(f"vector_recall_k  = {runtime_config['vector_recall_k']}")
    print(f"bm25_recall_k    = {runtime_config['bm25_recall_k']}")
    print(f"chunk_size       = {CHUNK_SIZE}")
    print(f"overlap          = {CHUNK_OVERLAP}")
    print(f"model            = {MODEL_NAME}")
    print(f"embedding        = {EMBEDDING_MODEL_NAME}")
    print(f"rerank_alpha     = {RERANK_ALPHA}")
    print(f"rerank_beta      = {RERANK_BETA}")
    print(f"rerank_gamma     = {RERANK_GAMMA}")
    print(f"hybrid_vector_w  = {HYBRID_VECTOR_WEIGHT}")
    print(f"hybrid_bm25_w    = {HYBRID_BM25_WEIGHT}")


def set_runtime_config(command: str):
    """
    解析 set 命令并动态修改运行时参数
    """
    parts = command.strip().split()

    if len(parts) != 3:
        print("set 命令格式错误。示例：set top_k 5")
        return

    _, key, value = parts

    if key == "top_k":
        try:
            top_k = int(value)
            if top_k <= 0:
                print("top_k 必须大于 0。")
                return
            runtime_config["top_k"] = top_k
            print(f"top_k 已更新为 {top_k}")

            if runtime_config["vector_recall_k"] < top_k:
                runtime_config["vector_recall_k"] = top_k
                print(f"已自动同步 vector_recall_k = {top_k}")
            if runtime_config["bm25_recall_k"] < top_k:
                runtime_config["bm25_recall_k"] = top_k
                print(f"已自动同步 bm25_recall_k = {top_k}")
            if runtime_config["recall_k"] < top_k:
                runtime_config["recall_k"] = top_k
                print(f"已自动同步 recall_k = {top_k}")
        except ValueError:
            print("top_k 必须是整数。")

    elif key == "threshold":
        try:
            threshold = float(value)
            if threshold < 0 or threshold > 1:
                print("threshold 建议设置在 0 到 1 之间。")
                return
            runtime_config["threshold"] = threshold
            print(f"threshold 已更新为 {threshold}")
        except ValueError:
            print("threshold 必须是数字。")

    elif key == "debug":
        if value.lower() == "on":
            runtime_config["debug"] = True
            print("debug 已开启。")
        elif value.lower() == "off":
            runtime_config["debug"] = False
            print("debug 已关闭。")
        else:
            print("debug 只能设置为 on 或 off。")

    elif key == "rerank":
        if value.lower() == "on":
            runtime_config["rerank"] = True
            print("rerank 已开启。")
        elif value.lower() == "off":
            runtime_config["rerank"] = False
            print("rerank 已关闭。")
        else:
            print("rerank 只能设置为 on 或 off。")

    elif key == "hybrid":
        if value.lower() == "on":
            runtime_config["hybrid"] = True
            print("hybrid 已开启。")
        elif value.lower() == "off":
            runtime_config["hybrid"] = False
            print("hybrid 已关闭。")
        else:
            print("hybrid 只能设置为 on 或 off。")

    elif key == "recall_k":
        try:
            recall_k = int(value)
            if recall_k <= 0:
                print("recall_k 必须大于 0。")
                return
            if recall_k < runtime_config["top_k"]:
                recall_k = runtime_config["top_k"]
                print(f"recall_k 不能小于 top_k，已自动调整为 {recall_k}")
            runtime_config["recall_k"] = recall_k
            print(f"recall_k 已更新为 {recall_k}")
        except ValueError:
            print("recall_k 必须是整数。")

    elif key == "vector_recall_k":
        try:
            vector_recall_k = int(value)
            if vector_recall_k <= 0:
                print("vector_recall_k 必须大于 0。")
                return
            if vector_recall_k < runtime_config["top_k"]:
                vector_recall_k = runtime_config["top_k"]
                print(f"vector_recall_k 不能小于 top_k，已自动调整为 {vector_recall_k}")
            runtime_config["vector_recall_k"] = vector_recall_k
            print(f"vector_recall_k 已更新为 {vector_recall_k}")
        except ValueError:
            print("vector_recall_k 必须是整数。")

    elif key == "bm25_recall_k":
        try:
            bm25_recall_k = int(value)
            if bm25_recall_k <= 0:
                print("bm25_recall_k 必须大于 0。")
                return
            if bm25_recall_k < runtime_config["top_k"]:
                bm25_recall_k = runtime_config["top_k"]
                print(f"bm25_recall_k 不能小于 top_k，已自动调整为 {bm25_recall_k}")
            runtime_config["bm25_recall_k"] = bm25_recall_k
            print(f"bm25_recall_k 已更新为 {bm25_recall_k}")
        except ValueError:
            print("bm25_recall_k 必须是整数。")

    else:
        print(f"不支持的配置项: {key}")
