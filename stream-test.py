from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="fake-key"
)

# 流式输出
stream = client.chat.completions.create(
    model="Qwen/Qwen2-0.5B-Instruct",
    messages=[{"role": "user", "content": "介绍一下人工智能"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
