#!/usr/bin/env python3
"""
知识库加载脚本 - 从 Chroma 向量库提取内容供大模型使用

用法:
    # 列出所有知识库
    python3 load_knowledge.py --list

    # 获取知识库大纲
    python3 load_knowledge.py --outline crm_knowledge

    # 导出知识库全部内容（作为大模型上下文）
    python3 load_knowledge.py --export crm_knowledge

    # 按主题检索相关内容
    python3 load_knowledge.py --query "经销商预警" --collection crm_knowledge --num 10
"""

import argparse
import json
import sys
import os

# Chroma 数据路径
CHROMA_DATA_PATH = "/Volumes/Lextor2T/chroma_db/data"

# 将 chroma_db/scripts 加入 path 以复用 embedding 配置
sys.path.insert(0, "/Volumes/Lextor2T/chroma_db/scripts")

try:
    import chromadb
except ImportError:
    print("错误：未安装 chromadb，请运行: pip install chromadb", file=sys.stderr)
    sys.exit(1)


def get_client():
    return chromadb.PersistentClient(path=CHROMA_DATA_PATH)


def list_collections():
    """列出所有知识库及统计信息"""
    client = get_client()
    collections = client.list_collections()

    result = []
    for col in collections:
        result.append({
            "name": col.name,
            "count": col.count(),
            "description": (col.metadata or {}).get("description", "无描述")
        })

    print(json.dumps(result, ensure_ascii=False, indent=2))


def get_outline(collection_name):
    """获取知识库内容大纲"""
    client = get_client()
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        print(json.dumps({"error": f"知识库 '{collection_name}' 不存在"}, ensure_ascii=False))
        sys.exit(1)

    all_docs = collection.get(include=["metadatas"])

    sections = []
    seen = set()

    if all_docs.get("metadatas"):
        for meta in all_docs["metadatas"]:
            hierarchy = meta.get("hierarchy", "")
            section = meta.get("section_title", "")
            if hierarchy and hierarchy not in seen:
                seen.add(hierarchy)
                sections.append({
                    "title": section,
                    "hierarchy": hierarchy,
                    "level": meta.get("header_level", 0)
                })

    sections.sort(key=lambda x: x.get("hierarchy", ""))

    result = {
        "collection": collection_name,
        "total_chunks": collection.count(),
        "sections": sections
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def export_collection(collection_name):
    """导出知识库全部内容为格式化文本"""
    client = get_client()
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        print(json.dumps({"error": f"知识库 '{collection_name}' 不存在"}, ensure_ascii=False))
        sys.exit(1)

    all_docs = collection.get(include=["documents", "metadatas"])

    if not all_docs.get("documents"):
        print(json.dumps({"error": "知识库为空"}, ensure_ascii=False))
        sys.exit(1)

    # 按 hierarchy 分组排序
    chunks = []
    for doc, meta in zip(all_docs["documents"], all_docs["metadatas"]):
        chunks.append({
            "content": doc,
            "hierarchy": meta.get("hierarchy", "未分类"),
            "section": meta.get("section_title", ""),
            "level": meta.get("header_level", 0),
            "source": meta.get("file_name", "unknown")
        })

    chunks.sort(key=lambda x: x["hierarchy"])

    # 构建格式化文本
    output_parts = []
    output_parts.append(f"# 知识库：{collection_name}")
    output_parts.append(f"# 来源：{chunks[0]['source']}")
    output_parts.append(f"# 共 {len(chunks)} 个文档块")
    output_parts.append("")

    current_hierarchy = ""
    for chunk in chunks:
        h = chunk["hierarchy"]
        if h != current_hierarchy:
            current_hierarchy = h
            output_parts.append(f"\n{'='*60}")
            output_parts.append(f"## [{h}]")
            output_parts.append(f"{'='*60}")

        output_parts.append(chunk["content"])
        output_parts.append("")

    print("\n".join(output_parts))


def query_knowledge(query, collection_name=None, n_results=5):
    """按主题检索相关内容"""
    client = get_client()

    if collection_name:
        try:
            collections = [client.get_collection(name=collection_name)]
        except Exception:
            print(json.dumps({"error": f"知识库 '{collection_name}' 不存在"}, ensure_ascii=False))
            sys.exit(1)
    else:
        collections = client.list_collections()

    results = []
    for col in collections:
        try:
            query_results = col.query(query_texts=[query], n_results=n_results)
            if query_results["documents"] and query_results["documents"][0]:
                for doc, meta, dist in zip(
                    query_results["documents"][0],
                    query_results["metadatas"][0],
                    query_results["distances"][0]
                ):
                    results.append({
                        "collection": col.name,
                        "content": doc,
                        "similarity": round(1 - dist, 4),
                        "hierarchy": meta.get("hierarchy", ""),
                        "section": meta.get("section_title", "")
                    })
        except Exception as e:
            pass

    results.sort(key=lambda x: x["similarity"], reverse=True)
    results = results[:n_results]

    print(json.dumps(results, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="知识库加载工具")
    parser.add_argument("--list", action="store_true", help="列出所有知识库")
    parser.add_argument("--outline", metavar="NAME", help="获取知识库大纲")
    parser.add_argument("--export", metavar="NAME", help="导出知识库全部内容")
    parser.add_argument("--query", metavar="TEXT", help="按主题检索")
    parser.add_argument("--collection", metavar="NAME", help="指定检索的知识库")
    parser.add_argument("--num", type=int, default=5, help="检索返回数量")

    args = parser.parse_args()

    if args.list:
        list_collections()
    elif args.outline:
        get_outline(args.outline)
    elif args.export:
        export_collection(args.export)
    elif args.query:
        query_knowledge(args.query, args.collection, args.num)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
