# AI Terminal Chatbot (CLI)

A terminal chatbot with **streaming**, **per-session memory**, and pluggable providers for **OpenAI**, **Anthropic**, and **Hugging Face** (via `huggingface_hub` inference).

## Requirements

- Python 3.10+

## Setup

```bash
cd "ai-terminal-chatbot"
python3 -m venv .venv
source .venv/bin/activate
cp .env.example .env
```

Install the provider SDK you plan to use:

```bash
pip install openai
# or
pip install anthropic
# or (Hugging Face inference)
pip install huggingface_hub
```

## Configuration (`.env`)

Pick **one** provider:

- **OpenAI**
  - `PROVIDER=openai`
  - `OPENAI_API_KEY=...`
  - (optional) `OPENAI_MODEL=gpt-4.1-mini`
  - (optional) `OPENAI_BASE_URL=...` (OpenAI-compatible endpoint, e.g. local gateways)

- **Anthropic**
  - `PROVIDER=anthropic`
  - `ANTHROPIC_API_KEY=...`
  - (optional) `ANTHROPIC_MODEL=claude-3-5-sonnet-latest`

- **Hugging Face**
  - `PROVIDER=huggingface`
  - `HF_MODEL=org/repo` (a chat/instruct model on the Hub)
  - (recommended) `HF_TOKEN=...` from [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
  - (optional) `HF_BASE_URL=...` if you run a compatible server (TGI/vLLM) instead of the default hosted inference routing

### Which Hugging Face model is actually used?

The model is **`HF_MODEL` from your environment** (loaded in `load_settings()`), with a code default if unset:

```29:38:/home/raul/Documentos/PERSONAL/AI Engineer/Projects/ai-terminal-chatbot/aichat/config.py
    return Settings(
        provider=os.getenv("PROVIDER", "openai"),
        debug=env_bool("AICHAT_DEBUG") or env_bool("DEBUG"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        openai_base_url=os.getenv("OPENAI_BASE_URL"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
        hf_model=os.getenv("HF_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct"),
        hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"),
        hf_base_url=os.getenv("HF_BASE_URL"),
```

That value is passed into the provider factory:

```30:35:/home/raul/Documentos/PERSONAL/AI Engineer/Projects/ai-terminal-chatbot/aichat/providers/factory.py
    if provider in ("huggingface", "hf"):
        return HuggingFaceProvider(
            model=settings.hf_model,
            token=settings.hf_token,
            base_url=settings.hf_base_url,
        )
```

And then used for the HF API call:

```20:30:/home/raul/Documentos/PERSONAL/AI Engineer/Projects/ai-terminal-chatbot/aichat/providers/huggingface_provider.py
        self._client = InferenceClient(model=model, api_key=token, base_url=base_url)
        self._model = model

    def stream_chat(self, messages: list[Message]) -> Iterator[str]:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=payload,
            stream=True,
            max_tokens=1024,
        )
```

### Debug: print provider/model right before each LLM call

Set:

```bash
export AICHAT_DEBUG=1
```

This prints a one-line debug banner to **stderr** immediately before streaming:

```18:41:/home/raul/Documentos/PERSONAL/AI Engineer/Projects/ai-terminal-chatbot/aichat/cli.py
def print_llm_debug(settings: Settings, where: str) -> None:
    """Print which provider/model will be used for the next LLM call (stderr, optional)."""
    if not settings.debug:
        return
    ...
```

## Usage

### Interactive chat (streaming)

```bash
python3 -m aichat chat --session demo
```

In-chat commands:

- `/reset` clears the session
- `/save` saves the session
- `/exit` exits

### Single question

```bash
python3 -m aichat ask "Summarize this text in 5 bullets: ..."
```

### Export a session

```bash
python3 -m aichat export --session demo --out demo.json
```

## Portfolio notes (what this demonstrates)

- **Real streaming**: tokens/chunks print as they arrive.
- **Persistent sessions**: `chat --session X` stores `.sessions/X.json`.
- **Swappable providers**: change `PROVIDER` without rewriting the CLI loop.
- **Clean structure**: `providers/` interface + factory + small persistence layer.

## Project structure

- `aichat/cli.py`: CLI commands
- `aichat/providers/`: OpenAI/Anthropic/Hugging Face clients
- `aichat/store.py`: JSON session persistence under `.sessions/`
