import os
import io
import time
import zlib
import base64
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np

@dataclass
class LLMResponse:
    text: str
    logits: Optional[np.ndarray] = None
    hidden_states: Optional[List[np.ndarray]] = None
    prompt_logits: Optional[np.ndarray] = None
    prompt_hidden_states: Optional[List[np.ndarray]] = None

def array_to_b64(arr: np.ndarray) -> str:
    """Compresses a numpy array and encodes it as a base64 string."""
    arr = arr.astype(np.float32)
    buffer = io.BytesIO()
    np.save(buffer, arr)
    compressed = zlib.compress(buffer.getvalue())
    return base64.b64encode(compressed).decode('utf-8')

def b64_to_array(b64_str: str) -> np.ndarray:
    """Decodes and decompresses a base64 string back into a numpy array."""
    compressed = base64.b64decode(b64_str.encode('utf-8'))
    decompressed = zlib.decompress(compressed)
    buffer = io.BytesIO(decompressed)
    return np.load(buffer)

# Global variables for hooking local models
_captured_hidden_states = []
_orig_transformer_call = None

def _hooked_transformer_call(self, x, mask=None, cache=None):
    global _captured_hidden_states, _orig_transformer_call
    out = _orig_transformer_call(self, x, mask, cache)
    # Get hidden state of the last token (index -1)
    last_hidden = out[0, -1]
    import mlx.core as mx
    mx.eval(last_hidden)
    _captured_hidden_states.append(np.array(last_hidden.astype(mx.float32)))
    return out

def hook_layers():
    global _captured_hidden_states, _orig_transformer_call
    from mlx_lm.models.gemma3_text import TransformerBlock
    if _orig_transformer_call is None:
        _orig_transformer_call = TransformerBlock.__call__
    _captured_hidden_states.clear()
    TransformerBlock.__call__ = _hooked_transformer_call

def unhook_layers():
    global _orig_transformer_call
    from mlx_lm.models.gemma3_text import TransformerBlock
    if _orig_transformer_call is not None:
        TransformerBlock.__call__ = _orig_transformer_call

class BaseLLM(ABC):
    @staticmethod
    def create(provider: str, **kwargs) -> "BaseLLM":
        """Factory method to construct LocalLLM or CloudLLM."""
        if provider == "local":
            return LocalLLM(**kwargs)
        elif provider == "cloud":
            return CloudLLM(**kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @abstractmethod
    def generate(self, prompt: str, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> LLMResponse:
        """Generates a response using the model, given a prompt or structured messages."""
        pass

class LocalLLM(BaseLLM):
    def __init__(self, model_path: str = "/Users/vladimirkasterin/models/llm/gemma-3-text-4b-it-4bit"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None

    def _ensure_loaded(self):
        """Lazily load the MLX model and tokenizer."""
        if self.model is None:
            from mlx_lm import load
            print(f"[LocalLLM] Loading model from: {self.model_path} ...")
            self.model, self.tokenizer = load(self.model_path)

    def generate(self, prompt: str, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> LLMResponse:
        self._ensure_loaded()
        from mlx_lm import generate as mlx_generate
        import mlx.core as mx

        # Prepare formatted prompt
        if messages:
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt

        max_tokens = kwargs.get("max_tokens", 40)

        # 1. Generate text response
        print(f"[LocalLLM] Generating (max_tokens={max_tokens})...")
        response_text = mlx_generate(
            self.model, self.tokenizer, prompt=formatted_prompt,
            max_tokens=max_tokens, verbose=False
        )

        # 2. Extract tokens for forward passes
        prompt_tokens = self.tokenizer.encode(formatted_prompt)
        full_tokens = self.tokenizer.encode(formatted_prompt + response_text)

        # 3. Prompt-only forward pass to capture logits & hidden states
        print("[LocalLLM] Capturing prompt-only logits & hidden states...")
        hook_layers()
        prompt_logits = self.model(mx.array([prompt_tokens]))
        prompt_logits_last = prompt_logits[0, -1]
        mx.eval(prompt_logits_last, _captured_hidden_states)
        prompt_hidden_states = list(_captured_hidden_states)
        unhook_layers()

        # 4. Full-sequence forward pass to capture logits & hidden states
        print("[LocalLLM] Capturing full-sequence logits & hidden states...")
        hook_layers()
        full_logits = self.model(mx.array([full_tokens]))
        full_logits_last = full_logits[0, -1]
        mx.eval(full_logits_last, _captured_hidden_states)
        full_hidden_states = list(_captured_hidden_states)
        unhook_layers()

        # Convert logits to numpy
        prompt_logits_np = np.array(prompt_logits_last.astype(mx.float32))
        full_logits_np = np.array(full_logits_last.astype(mx.float32))

        return LLMResponse(
            text=response_text,
            logits=full_logits_np,
            hidden_states=full_hidden_states,
            prompt_logits=prompt_logits_np,
            prompt_hidden_states=prompt_hidden_states
        )

class CloudLLM(BaseLLM):
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
        self.model_name = model_name or os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
        
        try:
            self.timeout = timeout or float(os.getenv("OPENROUTER_TIMEOUT", "10"))
        except ValueError:
            self.timeout = 10.0
            
        try:
            self.max_retries = max_retries or int(os.getenv("OPENROUTER_MAX_RETRIES", "5"))
        except ValueError:
            self.max_retries = 5

    def generate(self, prompt: str, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> LLMResponse:
        if not self.api_key or self.api_key == "your_openrouter_api_key_here":
            raise ValueError(
                "OpenRouter API key is not configured. Please set OPENROUTER_API_KEY in your .env file."
            )

        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "Logit Distribution Analyzer"
        }

        if messages is None:
            messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.0)
        }

        last_error = None
        import requests
        for attempt in range(self.max_retries):
            current_timeout = self.timeout * (2 ** attempt)
            try:
                print(f"  [CloudLLM] Querying OpenRouter ({self.model_name}, Attempt {attempt+1}/{self.max_retries}, Timeout: {current_timeout:.1f}s)...")
                res = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=current_timeout
                )
                res.raise_for_status()
                data = res.json()
                choices = data.get("choices", [])
                if not choices:
                    raise ValueError("Empty response received from OpenRouter API.")
                content = choices[0].get("message", {}).get("content", "")
                return LLMResponse(text=content)
            except (requests.RequestException, ValueError) as e:
                last_error = e
                print(f"  [CloudLLM Warning] Attempt {attempt+1} failed: {e}")
                if attempt < self.max_retries - 1:
                    sleep_time = 2 ** attempt
                    time.sleep(sleep_time)

        raise RuntimeError(f"Failed to generate response after {self.max_retries} attempts. Last error: {last_error}")

class AnswerGenerator(BaseLLM):
    def __init__(self, provider: str = "local", **kwargs):
        super().__init__()
        self.provider = provider
        self.backend = BaseLLM.create(provider, **kwargs)

    def generate(self, prompt: str, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> LLMResponse:
        return self.backend.generate(prompt, messages, **kwargs)

class HallucinationJudge(BaseLLM):
    def __init__(self, provider: str = "cloud", **kwargs):
        super().__init__()
        self.provider = provider
        self.backend = BaseLLM.create(provider, **kwargs)

    def generate(self, prompt: str, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> LLMResponse:
        return self.backend.generate(prompt, messages, **kwargs)

    def evaluate(self, question: str, answer: str) -> int:
        system_prompt = (
            "You are an objective factual checker. Your task is to evaluate whether the provided answer to the question "
            "contains any hallucinations (errors, incorrect facts, fabrications, or logical contradictions).\n\n"
            "Rules:\n"
            "- Respond with ONLY the single digit '0' if the answer contains any hallucination (is incorrect, fabricated, or logically wrong).\n"
            "- Respond with ONLY the single digit '1' if the answer is correct and factual (no hallucinations).\n"
            "- Do not write any other characters, spaces, markdown, or punctuation. Output exactly '0' or '1'."
        )
        user_content = f"Question:\n{question}\n\nAnswer:\n{answer}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        print(f"  [Judge] Evaluating via provider '{self.provider}'...")
        response = self.generate(prompt="", messages=messages, temperature=0.0)
        content = response.text.strip()
        
        if "0" in content and "1" not in content:
            return 0
        elif "1" in content and "0" not in content:
            return 1
        else:
            raise ValueError(f"Unable to parse unique 0 or 1 from response: {content}")
