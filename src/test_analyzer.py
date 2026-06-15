import os
import sys
import yaml
import csv
import json
import base64
import zlib
import io
import pytest
import numpy as np
import requests
from unittest.mock import MagicMock, patch

from llm import (
    array_to_b64,
    b64_to_array,
    BaseLLM,
    LocalLLM,
    CloudLLM,
    AnswerGenerator,
    HallucinationJudge,
    hook_layers,
    unhook_layers
)
from inference import (
    decode_token,
    get_top_tokens,
    plot_logit_distribution,
    run_local_inference,
    run_judge_evaluation,
    aggregate_data_to_csv,
    stream_prompts_from_yaml
)
from judge import evaluate_hallucination
from main import main

# 1. Helper Tests
def test_array_to_b64_and_back():
    arr = np.array([1.0, 2.0, 3.5], dtype=np.float32)
    b64 = array_to_b64(arr)
    arr_back = b64_to_array(b64)
    assert np.allclose(arr, arr_back)

# 2. BaseLLM Factory Tests
def test_base_llm_factory():
    local_llm = BaseLLM.create("local", model_path="dummy_path")
    assert isinstance(local_llm, LocalLLM)
    assert local_llm.model_path == "dummy_path"

    cloud_llm = BaseLLM.create("cloud", api_key="dummy_key", model_name="dummy_model")
    assert isinstance(cloud_llm, CloudLLM)
    assert cloud_llm.api_key == "dummy_key"
    assert cloud_llm.model_name == "dummy_model"

    with pytest.raises(ValueError):
        BaseLLM.create("invalid_provider")

# 3. CloudLLM Tests
@patch("requests.post")
def test_cloud_llm_generate_success(mock_post):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Hello world"}}]
    }
    mock_response.raise_for_status = MagicMock()
    mock_post.return_value = mock_response

    cloud_llm = CloudLLM(api_key="valid_key", model_name="llama", timeout=5, max_retries=2)
    res = cloud_llm.generate("Hi")
    assert res.text == "Hello world"
    assert res.logits is None
    assert res.hidden_states is None

def test_cloud_llm_missing_api_key():
    cloud_llm = CloudLLM(api_key="your_openrouter_api_key_here")
    with pytest.raises(ValueError, match="OpenRouter API key is not configured"):
        cloud_llm.generate("test")

@patch("requests.post")
def test_cloud_llm_generate_retries_and_fail(mock_post):
    # Raise a proper requests.RequestException
    mock_post.side_effect = requests.RequestException("Connection error")
    cloud_llm = CloudLLM(api_key="valid_key", timeout=1, max_retries=2)
    with pytest.raises(RuntimeError, match="Failed to generate response after 2 attempts"):
        cloud_llm.generate("test")

# 4. LocalLLM Mocked Tests
@patch("mlx_lm.load")
@patch("mlx_lm.generate")
@patch("mlx.core.array")
@patch("mlx.core.eval")
def test_local_llm_generate(mock_eval, mock_array, mock_generate, mock_load):
    # Mock load
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode.side_effect = lambda text: [1, 2, 3]
    mock_tokenizer.apply_chat_template.return_value = "formatted prompt"
    mock_load.return_value = (mock_model, mock_tokenizer)

    # Mock mlx-lm generate
    mock_generate.return_value = "Local response"

    # Mock model call output
    mock_logits = MagicMock()
    mock_logits.__getitem__.return_value = MagicMock()
    mock_model.return_value = mock_logits

    local_llm = LocalLLM(model_path="dummy_mlx_model")
    
    # Check lazy loading
    assert local_llm.model is None
    res = local_llm.generate("Hello", messages=[{"role": "user", "content": "Hello"}])
    
    assert local_llm.model is not None
    assert res.text == "Local response"
    assert res.logits is not None
    assert res.prompt_logits is not None

# Test hooking/unhooking explicitly
def test_hooking_layers():
    mock_block = MagicMock()
    mock_block.__call__ = lambda self, x, mask=None, cache=None: np.array([[[1.0]]])
    
    with patch("mlx_lm.models.gemma3_text.TransformerBlock", mock_block, create=True):
        hook_layers()
        unhook_layers()

# 5. AnswerGenerator and HallucinationJudge Wrapper Tests
def test_answer_generator_routing():
    mock_backend = MagicMock()
    with patch.object(BaseLLM, "create", return_value=mock_backend) as mock_create:
        generator = AnswerGenerator(provider="local", model_path="dummy")
        mock_create.assert_called_with("local", model_path="dummy")
        
        generator.generate("test prompt")
        mock_backend.generate.assert_called_with("test prompt", None)

@patch("requests.post")
def test_hallucination_judge_evaluate(mock_post):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "1"}}]
    }
    mock_response.raise_for_status = MagicMock()
    mock_post.return_value = mock_response

    judge = HallucinationJudge(provider="cloud", api_key="valid_key")
    label = judge.evaluate("What color is sky?", "It is blue.")
    assert label == 1

    # Test hallucination case (0)
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "0"}}]
    }
    label = judge.evaluate("What color is sky?", "It is green.")
    assert label == 0

    # Test unparseable response
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "maybe"}}]
    }
    with pytest.raises(ValueError, match="Unable to parse unique 0 or 1"):
        judge.evaluate("What color is sky?", "It is green.")

# Test judge.py wrapper
@patch("judge.HallucinationJudge")
def test_evaluate_hallucination_wrapper(mock_judge_class):
    mock_judge = MagicMock()
    mock_judge.evaluate.return_value = 1
    mock_judge_class.return_value = mock_judge
    
    label = evaluate_hallucination("Q", "A")
    assert label == 1
    mock_judge_class.assert_called_once()

# 6. Inference Utils Tests
def test_decode_token():
    mock_tokenizer = MagicMock()
    mock_tokenizer.decode.return_value = "decoded_token"
    assert decode_token(mock_tokenizer, 12) == "decoded_token"

    # Test fallback via empty decode output (which triggers check for if not val)
    mock_tokenizer.decode.return_value = ""
    mock_tokenizer._tokenizer.convert_ids_to_tokens.return_value = "fallback_token"
    assert decode_token(mock_tokenizer, 12) == "fallback_token"

    # Test complete failure fallback by raising exception
    mock_tokenizer.decode.side_effect = Exception("error")
    assert decode_token(mock_tokenizer, 12) == "<id_12>"

def test_get_top_tokens():
    mock_tokenizer = MagicMock()
    mock_tokenizer.decode.side_effect = lambda idx: f"tok_{idx[0]}"
    logits = np.array([0.1, 2.5, -1.0, 4.0]) # indices: 0, 1, 2, 3
    # Sorted rankings: 3 (val 4.0), 1 (val 2.5), 0 (val 0.1), 2 (val -1.0)
    tops = get_top_tokens(logits, mock_tokenizer, k=2)
    assert len(tops) == 2
    assert tops[0]["token_id"] == 3
    assert tops[1]["token_id"] == 1

def test_plot_logit_distribution(tmp_path):
    mock_tokenizer = MagicMock()
    mock_tokenizer.decode.return_value = "test_tok"
    logits = np.random.randn(100)
    plot_path = tmp_path / "plot.png"
    plot_logit_distribution(logits, mock_tokenizer, "Test Title", str(plot_path))
    assert plot_path.exists()

# 7. Workflow & Subcommand Tests
def test_run_local_inference_caching(tmp_path):
    prompts_file = tmp_path / "prompts.yaml"
    output_dir = tmp_path / "results"
    
    # Create prompts.yaml
    prompts_data = {
        "prompts": [
            {"id": 1, "text": "Question 1"},
            {"id": 2, "text": "Question 2"}
        ]
    }
    with open(prompts_file, "w") as f:
        yaml.dump(prompts_data, f)

    # Pre-cache results_1.yaml to test caching mechanism
    os.makedirs(output_dir, exist_ok=True)
    cached_data = {
        "prompt_id": 1,
        "prompt_text": "Question 1",
        "response_text": "Cached response",
        "prompt_only": {"top_tokens": []},
        "full_sequence": {"top_tokens": []},
        "hallucination_label": 1
    }
    with open(output_dir / "results_1.yaml", "w") as f:
        yaml.dump(cached_data, f)

    # Mock LocalLLM generate for the remaining prompts
    mock_response = MagicMock()
    mock_response.text = "Model generated response"
    mock_response.prompt_logits = np.random.randn(10)
    mock_response.logits = np.random.randn(10)
    mock_response.prompt_hidden_states = [np.random.randn(5)]
    mock_response.hidden_states = [np.random.randn(5)]

    # Mock local generator
    with patch("inference.AnswerGenerator") as mock_gen_class:
        mock_generator = MagicMock()
        mock_generator.generate.return_value = mock_response
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode.return_value = "tok"
        mock_tokenizer.apply_chat_template.return_value = "formatted"
        mock_generator.backend.tokenizer = mock_tokenizer
        mock_gen_class.return_value = mock_generator

        results = run_local_inference(
            prompts_file=str(prompts_file),
            output_dir=str(output_dir),
            model_path="dummy_path",
            max_tokens=20
        )

        assert len(results) == 2
        # Check cached loaded properly
        assert results[0]["response_text"] == "Cached response"
        assert results[0]["hallucination_label"] == 1
        # Check new generated properly
        assert results[1]["response_text"] == "Model generated response"
        assert os.path.exists(output_dir / "results_2.yaml")

def test_run_judge_evaluation(tmp_path):
    output_dir = tmp_path / "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save a results yaml without label
    results_data = {
        "prompt_id": 1,
        "prompt_text": "Question 1",
        "response_text": "Answer 1",
        "hallucination_label": None
    }
    with open(output_dir / "results_1.yaml", "w") as f:
        yaml.dump(results_data, f)

    # Mock HallucinationJudge
    with patch("inference.HallucinationJudge") as mock_judge_class:
        mock_judge = MagicMock()
        mock_judge.evaluate.return_value = 0
        mock_judge_class.return_value = mock_judge

        run_judge_evaluation(
            output_dir=str(output_dir),
            provider="cloud",
            model_name="dummy_judge_model",
            api_key="valid_key"
        )
        
        # Load and verify it updated
        with open(output_dir / "results_1.yaml", "r") as f:
            updated_data = yaml.safe_load(f)
        assert updated_data["hallucination_label"] == 0

def test_aggregate_data_to_csv(tmp_path):
    output_dir = tmp_path / "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create two result files
    res1 = {
        "prompt_text": "Q1",
        "response_text": "A1",
        "hallucination_label": 0, # is_hallucination = 1
        "full_sequence": {
            "logits_b64": array_to_b64(np.array([1.0, 2.0])),
            "hidden_states_b64": {
                "layer_0": array_to_b64(np.array([0.1])),
                "layer_1": array_to_b64(np.array([0.2]))
            }
        }
    }
    res2 = {
        "prompt_text": "Q2",
        "response_text": "A2",
        "hallucination_label": 1, # is_hallucination = 0
        "full_sequence": {
            "logits_b64": array_to_b64(np.array([3.0, 4.0])),
            "hidden_states_b64": {
                "layer_0": array_to_b64(np.array([0.3])),
                "layer_1": array_to_b64(np.array([0.4]))
            }
        }
    }
    with open(output_dir / "results_1.yaml", "w") as f:
        yaml.dump(res1, f)
    with open(output_dir / "results_2.yaml", "w") as f:
        yaml.dump(res2, f)
        
    csv_path = tmp_path / "aggregated.csv"
    aggregate_data_to_csv(str(output_dir), str(csv_path))
    
    assert csv_path.exists()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        
    assert len(rows) == 2
    assert rows[0]["question"] == "Q1"
    assert rows[0]["answer"] == "A1"
    assert rows[0]["is_hallucination"] == "1"
    assert rows[1]["question"] == "Q2"
    assert rows[1]["answer"] == "A2"
    assert rows[1]["is_hallucination"] == "0"

# 8. CLI Entrypoint Tests
@patch("main.run_local_inference")
@patch("main.run_judge_evaluation")
@patch("main.aggregate_data_to_csv")
def test_main_cli_commands(mock_agg, mock_judge, mock_inference):
    # Test pipeline command default with mock environment variable
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "some_key"}), patch("sys.argv", ["main.py"]):
        main()
        mock_inference.assert_called_once()
        mock_judge.assert_called_once()

    # Reset mocks
    mock_inference.reset_mock()
    mock_judge.reset_mock()
    mock_agg.reset_mock()

    # Test generate command
    with patch("sys.argv", ["main.py", "generate", "--max-tokens", "15"]):
        main()
        mock_inference.assert_called_once()
        assert mock_inference.call_args[1]["max_tokens"] == 15
        mock_judge.assert_not_called()

    # Reset mocks
    mock_inference.reset_mock()

    # Test judge command
    with patch("sys.argv", ["main.py", "judge", "--provider", "local"]):
        main()
        mock_judge.assert_called_once()
        assert mock_judge.call_args[1]["provider"] == "local"

    # Test aggregate command
    with patch("sys.argv", ["main.py", "aggregate", "--csv-path", "test.csv"]):
        main()
        mock_agg.assert_called_once()
        assert mock_agg.call_args[1]["csv_path"] == "test.csv"

    # Test help command
    with patch("sys.argv", ["main.py", "help"]), patch("sys.exit") as mock_exit:
        main()
        mock_exit.assert_called_once_with(0)

def test_cli_parse_args():
    from cli import parse_args
    # Test fallback to pipeline
    with patch("sys.argv", ["main.py"]):
        args, _ = parse_args()
        assert args.command == "pipeline"

    # Test custom command
    with patch("sys.argv", ["main.py", "generate", "--max-tokens", "10"]):
        args, _ = parse_args()
        assert args.command == "generate"
        assert args.max_tokens == 10


def test_stream_prompts_from_yaml(tmp_path):
    # Test nested structure
    nested_yaml = tmp_path / "nested.yaml"
    with open(nested_yaml, "w") as f:
        f.write("""
config:
  dummy: true
prompts:
  - id: p1
    text: "T1"
  - id: p2
    text: |
      T2 line 1
      T2 line 2
""")
    prompts = list(stream_prompts_from_yaml(str(nested_yaml)))
    assert len(prompts) == 2
    assert prompts[0] == {"id": "p1", "text": "T1"}
    assert prompts[1] == {"id": "p2", "text": "T2 line 1\nT2 line 2\n"}

    # Test flat list structure
    flat_yaml = tmp_path / "flat.yaml"
    with open(flat_yaml, "w") as f:
        f.write("""
- id: p3
  text: "T3"
- id: p4
  text: "T4"
""")
    prompts = list(stream_prompts_from_yaml(str(flat_yaml)))
    assert len(prompts) == 2
    assert prompts[0] == {"id": "p3", "text": "T3"}
    assert prompts[1] == {"id": "p4", "text": "T4"}
