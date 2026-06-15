import os
from dotenv import load_dotenv
from llm import HallucinationJudge

# Load environment variables
load_dotenv()

def evaluate_hallucination(prompt: str, response: str) -> int:
    """
    Sends the prompt-response pair to OpenRouter to evaluate if the response contains hallucinations.
    Uses the refactored HallucinationJudge client.
    """
    api_key = os.getenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
    model_name = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")
    
    # HallucinationJudge uses the 'cloud' provider (OpenRouter API) by default
    judge = HallucinationJudge(provider="cloud", api_key=api_key, model_name=model_name)
    return judge.evaluate(prompt, response)
