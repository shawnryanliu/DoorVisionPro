#!/usr/bin/env python3
"""
千问对话脚本 - 通过 Ollama API 调用本地千问模型

用法:
    python3 qwen_chat.py --model qwen3:8b --message "你好"
    python3 qwen_chat.py --model qwen3:8b --message "你好" --history /tmp/qwen_chat_history.json

功能:
    - 调用本地 Ollama 的千问模型进行对话
    - 支持多轮对话历史记录
    - 自动管理对话上下文
"""

import argparse
import json
import os
import sys
import urllib.request
import urllib.error

OLLAMA_API = "http://localhost:11434/api/chat"


def load_history(history_path):
    """加载对话历史"""
    if history_path and os.path.exists(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_history(history_path, messages):
    """保存对话历史"""
    if history_path:
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=2)


def chat(model, message, history_path=None):
    """发送消息给千问并获取回复"""
    messages = load_history(history_path)
    messages.append({"role": "user", "content": message})

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_API,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print(f"错误：无法连接 Ollama 服务 - {e}", file=sys.stderr)
        sys.exit(1)
    except TimeoutError:
        print("错误：千问响应超时（120秒），可能是模型过大或机器负载过高", file=sys.stderr)
        sys.exit(1)

    assistant_msg = result.get("message", {})
    reply = assistant_msg.get("content", "")

    messages.append({"role": "assistant", "content": reply})
    save_history(history_path, messages)

    print(reply)


def main():
    parser = argparse.ArgumentParser(description="千问对话脚本")
    parser.add_argument("--model", required=True, help="Ollama 模型名称，如 qwen3:8b")
    parser.add_argument("--message", required=True, help="用户输入的消息")
    parser.add_argument("--history", default=None, help="对话历史文件路径（JSON）")
    args = parser.parse_args()

    chat(args.model, args.message, args.history)


if __name__ == "__main__":
    main()
