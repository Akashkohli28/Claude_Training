"""OpenRouter client (OpenAI-compatible). Falls back to DRY-RUN without a key."""
from . import config


class LLMClient:
    def __init__(self, api_key=None, model=None):
        self.api_key = config.OPENROUTER_API_KEY if api_key is None else api_key
        self.model = model or config.OPENROUTER_MODEL
        self.dry_run = not self.api_key
        self._client = None
        if not self.dry_run:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=config.OPENROUTER_BASE_URL)

    def chat(self, prompt, system, max_tokens=700, temperature=0.2):
        """Return the model's reply. Raises on API failure so callers can fail closed."""
        if self.dry_run:
            return f"[DRY-RUN — no API key set] Draft response for: {prompt[:90]}..."
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()
