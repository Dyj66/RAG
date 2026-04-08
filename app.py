import step_1_config as cfg
import step_7_cli as cli_mod
from rag_service import ChatRequest, service


class RagCliApp:
    """CLI 入口。仅负责命令行交互。"""

    def print_results(self, result: dict):
        print("\n--- 最终检索结果 ---")
        if not result["results"]:
            print("没有找到足够相关的内容。")
            return

        for i, item in enumerate(result["results"], start=1):
            line = f'[Top {i}] Chunk#{item["id"]} | 来源: {item["source"]}'
            if "vector_score" in item:
                line += f' | vector_score={item["vector_score"]:.4f}'
            if "bm25_score" in item:
                line += f' | bm25_score={item["bm25_score"]:.4f}'
            if "base_score" in item:
                line += f' | base_score={item["base_score"]:.4f}'
            if "retrieval_source" in item:
                line += f' | retrieval_source={item["retrieval_source"]}'
            if "rerank_score" in item:
                line += f' | rerank_score={item["rerank_score"]:.4f}'
            print(line)
            print(item["text"])
            print()

            if cfg.runtime_config["debug"] and "rerank_detail" in item:
                detail = item["rerank_detail"]
                print("  [rerank_detail]")
                print(f"  q_tokens        = {detail['q_tokens']}")
                print(f"  overlap_tokens  = {detail['overlap_tokens']}")
                print(f"  coverage        = {detail['coverage']:.4f}")
                print()

    def ask_question(self, question: str):
        try:
            result = service.chat(ChatRequest(query=question))
        except Exception as e:
            print(f"处理失败: {e}")
            return

        self.print_results(result)
        print("--- 最终回答 ---")
        print(result["answer"])
        print("\n--- 引用来源 ---")
        for ref in result["sources"]:
            print(f"- {ref}")

    def run(self):
        print("=== 本机版 RAG Demo（CLI）===")
        try:
            service.initialize(force_rebuild=False)
        except Exception as e:
            print(f"初始化失败: {e}")
            return

        cli_mod.print_help()

        while True:
            user_input = input("\n请输入问题或命令：").strip()
            if not user_input:
                continue

            lowered = user_input.lower()
            if lowered == "exit":
                print("程序已退出。")
                break
            if lowered == "help":
                cli_mod.print_help()
                continue
            if lowered == "reload":
                try:
                    print(service.reload()["message"])
                except Exception as e:
                    print(f"reload 失败: {e}")
                continue
            if lowered == "show config":
                cfg.show_config()
                continue
            if lowered.startswith("set "):
                cfg.set_runtime_config(user_input)
                continue

            self.ask_question(user_input)


def main():
    RagCliApp().run()


if __name__ == "__main__":
    main()
