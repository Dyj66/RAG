import json
from typing import Any

from pydantic import BaseModel, Field

from rag_service import ChatRequest, SearchRequest, service


class AgentInvokeRequest(BaseModel):
    action: str = Field(..., description="工具动作名")
    args: dict[str, Any] = Field(default_factory=dict, description="动作参数")
    trace_id: str | None = Field(default=None, description="可选链路追踪ID")


class RagAgentTool:
    """Agent 工具入口。仅负责 action 路由。"""

    def ensure_ready(self):
        service.ensure_ready()

    def describe_tools(self) -> dict[str, Any]:
        return {
            "tool_name": "rag_toolkit",
            "description": "RAG 检索与问答工具，供 Agent 在需要外部知识时调用。",
            "actions": [
                {
                    "name": "rag_search",
                    "description": "只检索，不生成答案。",
                    "args_schema": {
                        "query": "string, required",
                        "top_k": "int, optional",
                        "threshold": "float, optional",
                        "use_rerank": "bool, optional",
                        "use_hybrid": "bool, optional",
                        "task_type": "string, optional",
                        "history": "list, optional",
                    },
                },
                {
                    "name": "rag_chat",
                    "description": "检索并直接生成答案。",
                    "args_schema": {
                        "query": "string, required",
                        "top_k": "int, optional",
                        "threshold": "float, optional",
                        "use_rerank": "bool, optional",
                        "use_hybrid": "bool, optional",
                        "task_type": "string, optional",
                        "history": "list, optional",
                        "temperature": "float, optional",
                    },
                },
                {"name": "health_check", "description": "检查工具可用性", "args_schema": {}},
                {"name": "reload_index", "description": "强制重建索引", "args_schema": {}},
                {"name": "describe_tools", "description": "查看工具定义", "args_schema": {}},
            ],
        }

    def invoke(self, request: AgentInvokeRequest) -> dict[str, Any]:
        self.ensure_ready()
        action = request.action.strip().lower()
        args = request.args or {}

        try:
            if action == "rag_search":
                result = service.search(SearchRequest(**args))
            elif action == "rag_chat":
                result = service.chat(ChatRequest(**args))
            elif action == "health_check":
                result = service.health()
            elif action == "reload_index":
                result = service.reload()
            elif action == "describe_tools":
                result = self.describe_tools()
            else:
                return {
                    "success": False,
                    "trace_id": request.trace_id,
                    "action": action,
                    "error": f"unsupported action: {action}",
                    "supported_actions": [
                        "describe_tools",
                        "rag_search",
                        "rag_chat",
                        "health_check",
                        "reload_index",
                    ],
                }

            return {
                "success": True,
                "trace_id": request.trace_id,
                "action": action,
                "result": result,
            }
        except Exception as e:
            return {
                "success": False,
                "trace_id": request.trace_id,
                "action": action,
                "error": str(e),
            }


agent_tool = RagAgentTool()


def handle_agent_call(payload: dict[str, Any]) -> dict[str, Any]:
    req = AgentInvokeRequest(**payload)
    return agent_tool.invoke(req)


if __name__ == "__main__":
    print("=== agent tool mode ===")
    print("输入 JSON，例如：")
    print('{"action": "rag_search", "args": {"query": "什么是RAG", "top_k": 3}}')
    print("输入 exit 退出。\n")

    while True:
        raw = input("agent_call> ").strip()
        if raw.lower() in {"exit", "quit"}:
            print("已退出。")
            break
        if not raw:
            continue

        try:
            payload = json.loads(raw)
            response = handle_agent_call(payload)
            print(json.dumps(response, ensure_ascii=False, indent=2))
        except Exception as e:
            print(json.dumps({"success": False, "error": str(e)}, ensure_ascii=False, indent=2))
