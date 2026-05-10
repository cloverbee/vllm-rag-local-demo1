# vllm-model — minimal RAG with Qdrant + vLLM

Small demo that builds a tiny **RAG** pipeline: embed snippets from a local text file, store them in **Qdrant**, retrieve relevant chunks for a question, then answer with a **vLLM** server exposed as an OpenAI-compatible API.

## What’s here

| File | Role |
|------|------|
| `rag_handwritten.py` | End-to-end script: chunk → embed → upsert → query → chat |
| `knowledge.txt` | Source knowledge (UTF-8); split by line into chunks |
| `requirements.txt` | Python dependencies for the script |

## Prerequisites

- **Python 3** with a virtual environment (recommended)
- **Qdrant** running locally (default `localhost:6333`)
- **vLLM** serving an OpenAI-compatible endpoint (default `http://localhost:8000/v1`)

Dependencies used in code:

- `qdrant-client`
- `sentence-transformers`
- `openai`

Install them in your venv:

```bash
pip install -r requirements.txt
```

## Setup

1. Start Qdrant (e.g. Docker or local install) on port **6333**.
2. Start vLLM with an OpenAI-compatible API on port **8000**, using a model id that matches the script (see below).
    ```bash
    python3 -m venv myenv

    source myenv/bin/activate

    pip install vllm

    vllm serve Qwen/Qwen2-0.5B-Instruct --port 8000

    python3 stream_chat.py
    ```

3. Create a venv, activate it, install dependencies.
4. Place or edit `knowledge.txt` next to `rag_handwritten.py`.

## Run

From the project directory:

```bash
python rag_handwritten.py
```

## License

MIT — see [LICENSE](LICENSE).