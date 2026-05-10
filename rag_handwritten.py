from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ====================== 1. 初始化工具 ======================
# 本地 Embedding 模型（你问的就是这个！）
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 向量库 Qdrant
qdrant = QdrantClient("localhost", port=6333)

# 本地 vLLM
llm = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="fake-key"
)

# ====================== 2. 读取本地 txt 文件 ======================
with open("knowledge.txt", "r", encoding="utf-8") as f:
    text = f.read()

# ====================== 3. 手写 Chunking 切块 ======================
# 按换行切分（最简单的切块方式）
chunks = [c.strip() for c in text.split("\n") if c.strip()]

print("✅ 文档切块完成：")
for i, c in enumerate(chunks):
    print(f"{i+1}. {c}")

# ====================== 4. 创建向量库集合 ======================
collection = "my_mini_rag"

try:
    qdrant.create_collection(
        collection_name=collection,
        vectors_config={"size": 384, "distance": "Cosine"}
    )
except:
    pass

# ====================== 5. 生成 Embedding 并存入 Qdrant ======================
vectors = embedding_model.encode(chunks)

points = [
    {"id": i, "vector": vectors[i].tolist(), "payload": {"text": chunks[i]}}
    for i in range(len(chunks))
]

qdrant.upsert(collection_name=collection, points=points)

# ====================== 6. RAG 问答 ======================
def ask(question):
    # 问题转向量
    q_vec = embedding_model.encode(question).tolist()

    # 检索最相似的2条
    # hits = qdrant.search(collection, q_vec, limit=2)
    hits = qdrant.query_points(
            collection_name=collection,
            query=q_vec,
            limit=2
        ).points

    # 拼接上下文
    context = "\n".join([hit.payload["text"] for hit in hits])

    # 给 vLLM 的 prompt
    prompt = f"""根据以下资料回答问题：

资料：
{context}

问题：{question}
"""

    # 调用 vLLM
    response = llm.chat.completions.create(
        model="Qwen/Qwen2-0.5B-Instruct",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# ====================== 测试 ======================
if __name__ == "__main__":
    ans = ask("vLLM是什么？")
    print("\n===== RAG 回答 =====")
    print(ans)