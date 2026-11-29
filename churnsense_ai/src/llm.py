"""LLM provider abstraction: OpenAI, Groq, Gemini (OpenAI-compatible), local Ollama, or offline fallback.
Set in config.yaml -> genai.provider, and API key via env var (OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY)."""
import os, json, urllib.request
from src.utils import log

ENDPOINTS = {"openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
             "groq":   ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
             "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY")}

class LLM:
    def __init__(self, cfg):
        g = cfg.get("genai", {})
        self.provider, self.model = g.get("provider", "offline"), g.get("model", "gpt-4o-mini")
        self.temperature = g.get("temperature", 0.4)

    def chat(self, system, user, max_tokens=600):
        try:
            if self.provider in ENDPOINTS: return self._openai_compat(system, user, max_tokens)
            if self.provider == "ollama":  return self._ollama(system, user)
        except Exception as e:
            log.warning(f"LLM call failed ({e}); using offline fallback")
        return None   # caller falls back to a template

    def _post(self, url, body, headers):
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=60) as r: return json.loads(r.read())

    def _openai_compat(self, system, user, max_tokens):
        url, env = ENDPOINTS[self.provider]; key = os.environ[env]
        r = self._post(url, {"model": self.model, "temperature": self.temperature, "max_tokens": max_tokens,
                             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                       {"Authorization": f"Bearer {key}"})
        return r["choices"][0]["message"]["content"].strip()

    def _ollama(self, system, user):
        r = self._post("http://localhost:11434/api/chat", {"model": self.model, "stream": False,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, {})
        return r["message"]["content"].strip()
