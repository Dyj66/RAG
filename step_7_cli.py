def print_help():
    """
    打印命令说明
    """
    print(
        """
可用命令：
1. 直接输入问题
   例如：什么是 RAG

2. 输入 reload
   作用：清空缓存并重建知识库和索引

3. 输入 show config
   作用：查看当前运行时参数

4. 输入 set top_k 5
   作用：动态设置最终保留结果数量

5. 输入 set threshold 0.60
   作用：动态设置向量检索阈值

6. 输入 set debug on
   作用：打开 debug

7. 输入 set debug off
   作用：关闭 debug

8. 输入 set rerank on
   作用：开启轻量 rerank

9. 输入 set rerank off
   作用：关闭 rerank

10. 输入 set hybrid on
    作用：开启 hybrid 检索

11. 输入 set hybrid off
    作用：关闭 hybrid 检索（退化为单路 FAISS）

12. 输入 set recall_k 8
    作用：设置单路向量检索召回数（兼容项）

13. 输入 set vector_recall_k 8
    作用：设置 hybrid 模式下 FAISS 召回数

14. 输入 set bm25_recall_k 8
    作用：设置 hybrid 模式下 BM25 召回数

15. 输入 help
    作用：查看命令说明

16. 输入 exit
    作用：退出程序
"""
    )
