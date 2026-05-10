from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="fake-key"
)

response = client.chat.completions.create(
    model="Qwen/Qwen2-0.5B-Instruct",
    messages=[{"role": "user", "content": "你好, 请介绍下你自己"}]
)

print(response.choices[0].message.content)
