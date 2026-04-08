import os
# from pypdf import PdfReader
import re
import pdfplumber

# 加载文件总入口
def load_documents(folder_path: str) -> list[dict]:
    documents = []
    documents.extend(load_txt_documents(folder_path))
    documents.extend(load_md_documents(folder_path))
    documents.extend(load_pdf_documents(folder_path))
    return documents


# 加载txt文件
def load_txt_documents(folder_path: str) -> list[dict]:
    documents = []

    if not os.path.exists(folder_path):
        print(f"文件夹不存在: {folder_path}")
        return documents

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".txt"):
            file_path = os.path.join(folder_path, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        documents.append(
                            {
                                "doc_id": filename,
                                "source": filename,
                                "file_type": "txt",
                                "content": content,
                                "metadata": {"path": file_path},
                            }
                        )
                        print(f"已加载 TXT 文件: {filename}")
            except Exception as e:
                print(f"读取 TXT 文件失败: {filename}, 错误: {e}")

    return documents


# 加载md文件
def load_md_documents(folder_path: str) -> list[dict]:
    documents = []

    if not os.path.exists(folder_path):
        print(f"文件夹不存在: {folder_path}")
        return documents

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".md"):
            file_path = os.path.join(folder_path, filename)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        documents.append(
                            {
                                "doc_id": filename,
                                "source": filename,
                                "file_type": "md",
                                "content": content,
                                "metadata": {"path": file_path},
                            }
                        )
                        print(f"已加载 Markdown 文件: {filename}")
            except Exception as e:
                print(f"读取 Markdown 文件失败: {filename}, 错误: {e}")

    return documents


# 加载pdf文件
def load_pdf_documents(folder_path: str) -> list[dict]:
    documents = []

    if not os.path.exists(folder_path):
        print(f"文件夹不存在: {folder_path}")
        return documents

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)

            try:
                # reader = PdfReader(file_path)
                extracted_pages = 0
                with pdfplumber.open(file_path) as pdf:
                    for page_index, page in enumerate(pdf.pages, start=1):
                        text = page.extract_text()
                        if text:
                            text = clean_pdf_text(text)

                        if text:
                            documents.append(
                                {
                                    "doc_id": f"{filename}#page={page_index}",
                                    "source": filename,
                                    "file_type": "pdf",
                                    "content": text,
                                    "metadata": {
                                        "path": file_path,
                                        "page": page_index,
                                    },
                                }
                            )
                            extracted_pages += 1

                print(f"已加载 PDF 文件: {filename}，提取 {extracted_pages} 页文本")
            except Exception as e:
                print(f"读取 PDF 文件失败: {filename}, 错误: {e}")

    return documents



# 处理换行
def normalize_line_breaks(text: str) -> str:
    """
    轻量规范化换行：
    1. 保留空行作为段落边界
    2. 普通单换行合并为空格
    3. 压缩多余空行
    """
    if not text:
        return ""

    # 统一换行
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 先把连续 2 个及以上换行替换成一个特殊段落分隔符
    text = re.sub(r"\n\s*\n+", "<<<PARA>>>", text)

    # 剩余单换行，视为段内换行，替换成空格
    text = re.sub(r"\n", " ", text)

    # 恢复段落分隔
    text = text.replace("<<<PARA>>>", "\n\n")

    # 压缩多余空格
    text = re.sub(r"[ \u3000]{2,}", " ", text)

    # 压缩多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# PDF 文本清洗 + 切分成段落
def clean_pdf_text(text: str) -> str:
    """
    对 PDF 提取文本做轻量清洗：
    1. 统一空白
    2. 去掉明显页码噪声
    3. 去掉部分固定页眉页脚
    4. 去掉常见章节编号噪声
    5. 保留基本段落结构
    """
    if not text:
        return ""

    # 先统一换行和制表符
    text = text.replace("\r", "\n").replace("\t", " ")

    # 去掉常见特殊页码噪声，如：·· 95
    text = re.sub(r"^·+\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # 去掉纯页码行，如：95
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # 去掉一些明显的页眉页脚模式
    noisy_patterns = [
        r"^数智技术研究与应用.*$",
        r"^SmartTech Innovations.*$",
        r"^第\s*\d+\s*卷\s*第\s*\d+\s*期.*$",
        r"^\d{4}\s*年\s*\d+\s*月.*$",
        r"^网络首发时间.*$",
        r"^网络首发地址.*$",
        r"^.*，\s*等\s*：.*第\s*\d+\s*期.*$",
    ]
    for pattern in noisy_patterns:
        text = re.sub(pattern, "", text, flags=re.MULTILINE)

    # 去掉常见章节编号噪声，如：22 .. 11 / 33 .. 33 .. 11
    text = re.sub(r"\b\d+\s*\.\.\s*\d+(?:\s*\.\.\s*\d+)*\b", "", text)

    # 去掉多余空格（保留换行）
    text = re.sub(r"[ \u3000]{2,}", " ", text)

    # 处理中英文/符号间的一些异常空格
    text = re.sub(r"\s+([，。！？；：、）】》])", r"\1", text)
    text = re.sub(r"([（【《])\s+", r"\1", text)

    # 压缩连续空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 规范换行
    text = normalize_line_breaks(text)

    # 再压缩一下多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def is_low_value_paragraph(text: str) -> bool:
    """
    判断一个段落是不是低价值噪声段落
    """
    if not text:
        return True

    text = text.strip()

    # 1. 太短
    if len(text) < 20:
        return True

    # 2. 全是点、符号、空白之类
    if re.fullmatch(r"[\W_·\-\s\.]+", text):
        return True

    # 3. 中文和英文都太少，基本不像正文
    chinese_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    english_count = len(re.findall(r"[A-Za-z]", text))
    if chinese_count + english_count < 8:
        return True

    # 4. 明显图表/公式碎片
    noisy_keywords = [
        "le-1", "le-2", "图 7", "图 8", "图 1", "图 2",
        "字符概率分布", "信息熵", "PPL =", "Distinct-n ="
    ]
    if any(keyword in text for keyword in noisy_keywords):
        return True

    # 5. 像 et al. / al. / 单独碎片这种
    if len(text) < 40 and re.search(r"(et al\.?|al\.?)", text, flags=re.I):
        return True

    return False
def split_document_into_paragraphs(text: str) -> list[str]:
    """
    先按空行分段，再去掉空白段和低价值段
    """
    paragraphs = text.split("\n\n")
    results = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if is_low_value_paragraph(para):
            continue

        results.append(para)

    return results

# 切分chunk
def split_text(
    text: str, chunk_size: int, overlap: int, separators: list[str]
) -> list[str]:
    """
    更稳定的文本切分：
    1. 优先在靠近 chunk 末尾的位置找分隔符
    2. 如果分隔符太靠前，则忽略，直接按 chunk_size 切
    3. 避免切出大量极短碎片
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0:
        raise ValueError("overlap 不能小于 0")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size，否则会死循环")

    chunks = []
    text = text.strip()
    text_length = len(text)
    start = 0

    # 允许切分点的最小位置：至少要到窗口的 60% 之后，才认为是“有效切分点”
    min_split_pos = int(chunk_size * 0.6)

    while start < text_length:
        # 剩余内容不足一个 chunk，直接收尾
        if start + chunk_size >= text_length:
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        end = start + chunk_size
        window_text = text[start:end]

        split_pos = -1

        # 只接受“靠后”的分隔符
        for sep in separators:
            pos = window_text.rfind(sep)
            if pos >= min_split_pos and pos > split_pos:
                split_pos = pos

        if split_pos != -1:
            real_end = start + split_pos + 1
        else:
            # 如果没有合适的切分点，直接按窗口末尾切
            real_end = end

        chunk = text[start:real_end].strip()

        # 防止出现极短 chunk
        if len(chunk) < 20 and real_end < text_length:
            real_end = min(start + chunk_size, text_length)
            chunk = text[start:real_end].strip()

        if chunk:
            chunks.append(chunk)

        # 正常推进
        next_start = real_end - overlap
        if next_start <= start:
            next_start = real_end

        start = next_start

    return chunks

# 构建知识库
def build_knowledge_base(
    documents: list[dict],
    chunk_size: int,
    overlap: int,
    separators: list[str],
) -> list[dict]:
    """
    构建结构化知识库
    """
    kb = []
    chunk_id = 1

    for doc in documents:
        content = doc["content"]

        paragraphs = split_document_into_paragraphs(content)

        for para in paragraphs:
            if len(para) <= chunk_size:
                kb.append(
                    {
                        "id": chunk_id,
                        "doc_id": doc["doc_id"],
                        "source": doc["source"],
                        "file_type": doc["file_type"],
                        "text": para,
                        "metadata": doc["metadata"],
                    }
                )
                chunk_id += 1
            else:
                chunks = split_text(
                    para,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    separators=separators,
                )
                for chunk in chunks:
                    kb.append(
                        {
                            "id": chunk_id,
                            "doc_id": doc["doc_id"],
                            "source": doc["source"],
                            "file_type": doc["file_type"],
                            "text": chunk,
                            "metadata": doc["metadata"],
                        }
                    )
                    chunk_id += 1

    return kb


# documents = load_documents("/Users/dyj/vscode/20260403_AI/RAG/rag-19/docs_pdf")
# print(f"总共加载了 {len(documents)} 个文档。")
# for doc in documents:
#     print(
#         f"文档ID: {doc['doc_id']}, 来源: {doc['source']}, 类型: {doc['file_type']}, 内容预览: {doc['content'][:300]}..."
#     )

# kb = build_knowledge_base(
#     documents,
#     chunk_size=1000,
#     overlap=100,
#     separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";"],
# )

# print(f"\n构建的知识库包含 {len(kb)} 个文本块。")
# for item in kb:
#     print(
#         f"块ID: {item['id']}, 文档ID: {item['doc_id']}, 来源: {item['source']}, 类型: {item['file_type']}, 文本预览: {item['text']}..."
#     )
#     print()