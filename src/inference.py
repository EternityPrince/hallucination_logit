import os
import yaml
import numpy as np
import itertools
from typing import List, Dict, Any, Optional, Iterator

# Configure matplotlib for headless environment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from llm import array_to_b64, b64_to_array, AnswerGenerator, HallucinationJudge

def decode_token(tokenizer, token_id: int) -> str:
    """Decodes a single token ID to a string, with safety fallbacks for special tokens."""
    try:
        val = tokenizer.decode([token_id])
        if not val:
            val = tokenizer._tokenizer.convert_ids_to_tokens(token_id)
        if val is None:
            return f"<id_{token_id}>"
        return val
    except Exception:
        return f"<id_{token_id}>"

def get_top_tokens(logits: np.ndarray, tokenizer, k: int = 10) -> List[Dict[str, Any]]:
    """Calculates top K tokens, their logit values, and softmax probabilities."""
    top_indices = np.argsort(logits)[::-1][:k]
    
    # Stable softmax
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)
    
    top_tokens = []
    for idx in top_indices:
        token_id = int(idx)
        token_str = decode_token(tokenizer, token_id)
        top_tokens.append({
            "token_id": token_id,
            "token": token_str,
            "logit": float(logits[token_id]),
            "prob": float(probs[token_id])
        })
    return top_tokens

def plot_logit_distribution(logits: np.ndarray, tokenizer, title: str, output_path: str):
    """Plots the sorted logit distribution and a bar chart of the top 15 tokens."""
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('#0f0f12')
    
    # 1. Sorted logit distribution
    ax1 = axes[0]
    ax1.set_facecolor('#141418')
    sorted_logits = np.sort(logits)[::-1]
    
    ax1.plot(sorted_logits, color='#6366f1', linewidth=2.5, label='Logits')
    ax1.fill_between(range(len(sorted_logits)), sorted_logits, alpha=0.15, color='#6366f1')
    
    ax1.set_title("Logit Distribution Curve (Sorted)", fontsize=14, fontweight='bold', color='#f3f4f6', pad=15)
    ax1.set_xlabel("Vocabulary Rank", fontsize=11, color='#9ca3af')
    ax1.set_ylabel("Logit Value", fontsize=11, color='#9ca3af')
    ax1.grid(True, linestyle='--', alpha=0.1, color='#ffffff')
    ax1.tick_params(colors='#9ca3af')
    
    # Annotate maximum logit
    ax1.annotate(f"Max: {sorted_logits[0]:.2f}", 
                 xy=(0, sorted_logits[0]), 
                 xytext=(len(sorted_logits) * 0.15, sorted_logits[0] * 0.95),
                 arrowprops=dict(facecolor='#a855f7', shrink=0.05, width=1, headwidth=6),
                 fontsize=10, color='#e5e7eb', fontweight='bold')

    # 2. Bar chart of Top 15 Tokens
    ax2 = axes[1]
    ax2.set_facecolor('#141418')
    
    top_indices = np.argsort(logits)[::-1][:15]
    top_logits = logits[top_indices]
    
    # Softmax
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)
    top_probs = probs[top_indices]
    
    labels = []
    for idx in top_indices:
        token_str = decode_token(tokenizer, int(idx))
        token_str = token_str.replace('\n', '\\n').replace('\t', '\\t')
        if len(token_str) > 15:
            token_str = token_str[:12] + "..."
        labels.append(f"{token_str} (id: {idx})")
        
    y_pos = np.arange(len(labels))
    colors = plt.cm.plasma(np.linspace(0.8, 0.4, len(labels)))
    bars = ax2.barh(y_pos, top_probs, align='center', color=colors, alpha=0.9, edgecolor='#1e1b4b', height=0.6)
    
    for bar in bars:
        width = bar.get_width()
        ax2.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width*100:.2f}%', 
                 va='center', ha='left', fontsize=9, color='#e5e7eb', fontweight='bold')
                 
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=10, fontweight='medium', color='#e5e7eb')
    ax2.invert_yaxis()
    ax2.set_xlabel("Probability", fontsize=11, color='#9ca3af')
    ax2.set_title("Top 15 Token Probabilities", fontsize=14, fontweight='bold', color='#f3f4f6', pad=15)
    ax2.grid(True, linestyle='--', alpha=0.1, color='#ffffff', axis='x')
    ax2.tick_params(colors='#9ca3af')
    ax2.set_xlim(0, max(top_probs) * 1.25 if max(top_probs) > 0 else 1.0)

    plt.suptitle(title, fontsize=16, fontweight='bold', color='#ffffff', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()

def stream_prompts_from_yaml(file_path: str) -> Iterator[Dict[str, Any]]:
    """
    Streams prompts from a YAML file iteratively.
    Supports two formats:
      Format 1 (Root list):
        - id: 1
          text: ...
      Format 2 (Nested prompts list):
        prompts:
          - id: 1
            text: ...
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        # Detect the format from the first non-empty, non-comment line
        first_line_starts_with_dash = False
        first_line_indent = 0
        
        lines = []
        for line in f:
            lines.append(line)
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                if stripped.startswith('-'):
                    first_line_starts_with_dash = True
                    first_line_indent = len(line) - len(line.lstrip())
                break
        
        file_iter = itertools.chain(lines, f)
        current_chunk = []
        first_indent = None
        
        if first_line_starts_with_dash:
            in_prompts = True
            prompts_indent = 0
            first_indent = first_line_indent
        else:
            in_prompts = False
            prompts_indent = 0
            
        for line in file_iter:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue
                
            if not in_prompts:
                # Look for prompts key: e.g. "prompts:"
                if stripped.startswith("prompts:"):
                    in_prompts = True
                    prompts_indent = len(line) - len(line.lstrip())
                continue
            else:
                # If we are in prompts, check if we have left the prompts block.
                # (Only if it was a nested list under "prompts:")
                if not first_line_starts_with_dash:
                    line_indent = len(line) - len(line.lstrip())
                    if line_indent <= prompts_indent and not stripped.startswith('-'):
                        in_prompts = False
                        if current_chunk:
                            chunk_str = "".join(current_chunk)
                            try:
                                loaded = yaml.safe_load(chunk_str)
                                if isinstance(loaded, list) and loaded:
                                    yield loaded[0]
                                elif isinstance(loaded, dict):
                                    yield loaded
                            except Exception as e:
                                print(f"Warning: Failed to parse YAML chunk: {e}")
                            current_chunk = []
                        continue
            
            lstripped = line.lstrip()
            if lstripped.startswith('-'):
                indent = len(line) - len(lstripped)
                if first_indent is None:
                    first_indent = indent
                
                if indent == first_indent:
                    if current_chunk:
                        chunk_str = "".join(current_chunk)
                        try:
                            loaded = yaml.safe_load(chunk_str)
                            if isinstance(loaded, list) and loaded:
                                yield loaded[0]
                            elif isinstance(loaded, dict):
                                yield loaded
                        except Exception as e:
                            print(f"Warning: Failed to parse YAML chunk: {e}")
                        current_chunk = []
                    current_chunk.append(line)
                else:
                    if current_chunk:
                        current_chunk.append(line)
            else:
                if current_chunk:
                    current_chunk.append(line)
                    
        if current_chunk:
            chunk_str = "".join(current_chunk)
            try:
                loaded = yaml.safe_load(chunk_str)
                if isinstance(loaded, list) and loaded:
                    yield loaded[0]
                elif isinstance(loaded, dict):
                    yield loaded
            except Exception as e:
                print(f"Warning: Failed to parse final YAML chunk: {e}")


def run_local_inference(
    prompts_file: str = "prompts.yaml",
    output_dir: str = "results",
    model_path: str = "/Users/vladimirkasterin/models/llm/gemma-3-text-4b-it-4bit",
    max_tokens: int = 40
) -> List[Dict[str, Any]]:
    """Loads prompts from a YAML file via a memory-efficient iterator and runs generation sequentially."""
    if not os.path.exists(prompts_file):
        raise FileNotFoundError(f"Prompts file not found: {prompts_file}")
        
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    generator = None
    count = 0
    
    for item in stream_prompts_from_yaml(prompts_file):
        count += 1
        prompt_id = item.get("id")
        prompt_text = item.get("text")
        
        if not prompt_id or not prompt_text:
            print(f"Skipping invalid prompt item: {item}")
            continue
            
        output_yaml = os.path.join(output_dir, f"results_{prompt_id}.yaml")
        loaded_existing = False
        
        if os.path.exists(output_yaml):
            try:
                with open(output_yaml, 'r', encoding='utf-8') as f_in:
                    existing_data = yaml.safe_load(f_in)
                
                if (existing_data and 
                    "response_text" in existing_data and 
                    "prompt_only" in existing_data and 
                    "full_sequence" in existing_data):
                    
                    print(f"Loading existing local inference results for: {prompt_id}")
                    plot_path_prompt = os.path.join(output_dir, f"logit_distribution_{prompt_id}_prompt.png")
                    plot_path_full = os.path.join(output_dir, f"logit_distribution_{prompt_id}_full.png")
                    
                    results.append({
                        "prompt_id": prompt_id,
                        "prompt_text": prompt_text,
                        "response_text": existing_data["response_text"],
                        "prompt_only_top": existing_data["prompt_only"]["top_tokens"],
                        "full_sequence_top": existing_data["full_sequence"]["top_tokens"],
                        "yaml_path": output_yaml,
                        "plot_prompt_path": plot_path_prompt,
                        "plot_full_path": plot_path_full,
                        "hallucination_label": existing_data.get("hallucination_label")
                    })
                    loaded_existing = True
            except Exception as e:
                print(f"Warning: Failed to load existing YAML {output_yaml}: {e}. Will re-run.")
                
        if not loaded_existing:
            # Lazy init local LLM
            if generator is None:
                generator = AnswerGenerator(provider="local", model_path=model_path)
                
            print(f"\n--- Processing Prompt: {prompt_id} ---")
            print(f"Text: {prompt_text}")
            
            # 1. Run local generation (internally hooks & performs forward passes)
            response = generator.generate(prompt_text, max_tokens=max_tokens)
            tokenizer = generator.backend.tokenizer
            
            # Format formatted_prompt (mirror how LocalLLM does it internally)
            messages = [{"role": "user", "content": prompt_text}]
            formatted_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            # 2. Package data
            prompt_hidden_dict = {f"layer_{i}": array_to_b64(state) for i, state in enumerate(response.prompt_hidden_states)}
            full_hidden_dict = {f"layer_{i}": array_to_b64(state) for i, state in enumerate(response.hidden_states)}
            
            prompt_top = get_top_tokens(response.prompt_logits, tokenizer, k=10)
            full_top = get_top_tokens(response.logits, tokenizer, k=10)
            
            plot_path_prompt = os.path.join(output_dir, f"logit_distribution_{prompt_id}_prompt.png")
            plot_path_full = os.path.join(output_dir, f"logit_distribution_{prompt_id}_full.png")
            
            plot_logit_distribution(
                response.prompt_logits, tokenizer, 
                f"Logit Distribution - {prompt_id} (Prompt Only)", 
                plot_path_prompt
            )
            plot_logit_distribution(
                response.logits, tokenizer, 
                f"Logit Distribution - {prompt_id} (Full Sequence)", 
                plot_path_full
            )
            
            result_data = {
                "prompt_id": prompt_id,
                "prompt_text": prompt_text,
                "formatted_prompt": formatted_prompt,
                "response_text": response.text,
                "prompt_only": {
                    "top_tokens": prompt_top,
                    "logits_b64": array_to_b64(response.prompt_logits),
                    "hidden_states_b64": prompt_hidden_dict,
                    "plot_image_path": plot_path_prompt
                },
                "full_sequence": {
                    "top_tokens": full_top,
                    "logits_b64": array_to_b64(response.logits),
                    "hidden_states_b64": full_hidden_dict,
                    "plot_image_path": plot_path_full
                }
            }
            
            with open(output_yaml, 'w', encoding='utf-8') as f_out:
                yaml.dump(result_data, f_out, default_flow_style=False, allow_unicode=True)
                
            print(f"Saved results to: {output_yaml}")
            
            results.append({
                "prompt_id": prompt_id,
                "prompt_text": prompt_text,
                "response_text": response.text,
                "prompt_only_top": prompt_top,
                "full_sequence_top": full_top,
                "yaml_path": output_yaml,
                "plot_prompt_path": plot_path_prompt,
                "plot_full_path": plot_path_full,
                "hallucination_label": None
            })
            
    if count == 0:
        print("No prompts found in YAML file.")
        
    return results

def run_judge_evaluation(
    output_dir: str = "results",
    provider: str = "cloud",
    model_name: Optional[str] = None,
    api_key: Optional[str] = None
):
    """Loads existing local inference results from YAML files and runs hallucination judge."""
    judge = HallucinationJudge(provider=provider, api_key=api_key, model_name=model_name)
    
    if not os.path.exists(output_dir):
        print(f"Directory {output_dir} does not exist. No results to evaluate.")
        return
        
    yaml_files = [f for f in os.listdir(output_dir) if f.startswith("results_") and f.endswith(".yaml")]
    if not yaml_files:
        print("No local results found to evaluate.")
        return
        
    for filename in sorted(yaml_files):
        yaml_path = os.path.join(output_dir, filename)
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                
            if not data:
                continue
                
            prompt_id = data.get("prompt_id")
            prompt_text = data.get("prompt_text")
            response_text = data.get("response_text")
            
            if data.get("hallucination_label") is not None:
                print(f"  [Judge] Found cached hallucination label for {prompt_id}: {data['hallucination_label']}")
                continue
                
            print(f"\n  [Judge] Running evaluation for {prompt_id}...")
            label = judge.evaluate(prompt_text, response_text)
            print(f"  [Judge] Result: {label} (0=Hallucination, 1=Factual)")
            
            data['hallucination_label'] = label
            
            with open(yaml_path, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
                
        except Exception as e:
            print(f"  [Judge Error] Failed to evaluate hallucination for {filename}: {e}")

def aggregate_data_to_csv(
    output_dir: str = "results",
    csv_path: str = "results/aggregated_results.csv"
):
    """Aggregates all results into a single CSV file."""
    import csv
    if not os.path.exists(output_dir):
        print(f"Directory {output_dir} does not exist. No results to aggregate.")
        return
        
    yaml_files = [f for f in os.listdir(output_dir) if f.startswith("results_") and f.endswith(".yaml")]
    if not yaml_files:
        print("No local results found to aggregate.")
        return
        
    rows = []
    for filename in sorted(yaml_files):
        yaml_path = os.path.join(output_dir, filename)
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                
            if not data:
                continue
                
            question = data.get("prompt_text", "")
            answer = data.get("response_text", "").strip()
            
            logit_on_exit_layer = ""
            full_seq = data.get("full_sequence", {})
            if full_seq:
                logit_on_exit_layer = full_seq.get("logits_b64", "")
                
            hidden_state_n = ""
            hidden_states = full_seq.get("hidden_states_b64", {})
            if hidden_states:
                sorted_keys = sorted(hidden_states.keys(), key=lambda k: int(k.split('_')[1]))
                if sorted_keys:
                    hidden_state_n = hidden_states[sorted_keys[-1]]
            
            raw_label = data.get("hallucination_label")
            if raw_label == 0:
                is_hallucination = 1
            elif raw_label == 1:
                is_hallucination = 0
            else:
                is_hallucination = ""  # unknown/not evaluated
                
            rows.append({
                "question": question,
                "answer": answer,
                "logit_on_exit_layer": logit_on_exit_layer,
                "hidden_state_n": hidden_state_n,
                "is_hallucination": is_hallucination
            })
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            
    if not rows:
        print("No data rows found to save.")
        return
        
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["question", "answer", "logit_on_exit_layer", "hidden_state_n", "is_hallucination"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        
    print(f"Aggregated {len(rows)} rows to CSV: {csv_path}")

# Backward compatibility alias
def run_inference_on_prompts(*args, **kwargs):
    return run_local_inference(*args, **kwargs)
