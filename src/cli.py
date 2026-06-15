import argparse
import sys

def parse_args():
    """Parses command line arguments for the Logit Distribution & Hallucination Analyzer CLI."""
    # If no arguments are passed, default to running the pipeline for backward compatibility
    if len(sys.argv) == 1:
        sys.argv.append("pipeline")
        
    parser = argparse.ArgumentParser(
        description="Logit Distribution & Hallucination Analyzer CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommands")
    
    # 1. Pipeline command
    parser_pipeline = subparsers.add_parser(
        "pipeline", 
        help="Run the full pipeline (local response generation + judge evaluation)"
    )
    parser_pipeline.add_argument("--prompts", default="prompts.yaml", help="Path to prompts YAML file")
    parser_pipeline.add_argument("--output-dir", default="results", help="Directory to save results")
    parser_pipeline.add_argument("--model-path", default="/Users/vladimirkasterin/models/llm/gemma-3-text-4b-it-4bit", help="Path to local model")
    parser_pipeline.add_argument("--max-tokens", type=int, default=40, help="Max tokens to generate")
    parser_pipeline.add_argument("--judge-provider", default="cloud", choices=["local", "cloud"], help="Judge backend provider")
    parser_pipeline.add_argument("--judge-model", help="Judge model name (defaults to OPENROUTER_MODEL env var)")
    
    # 2. Generate command
    parser_gen = subparsers.add_parser(
        "generate", 
        help="Run local response generation, logit and hidden state capture"
    )
    parser_gen.add_argument("--prompts", default="prompts.yaml", help="Path to prompts YAML file")
    parser_gen.add_argument("--output-dir", default="results", help="Directory to save results")
    parser_gen.add_argument("--model-path", default="/Users/vladimirkasterin/models/llm/gemma-3-text-4b-it-4bit", help="Path to local model")
    parser_gen.add_argument("--max-tokens", type=int, default=40, help="Max tokens to generate")
    
    # 3. Judge command
    parser_judge = subparsers.add_parser(
        "judge", 
        help="Run API-based judge to evaluate hallucination labels on generated responses"
    )
    parser_judge.add_argument("--output-dir", default="results", help="Directory containing generated YAML results")
    parser_judge.add_argument("--provider", default="cloud", choices=["local", "cloud"], help="Judge backend provider")
    parser_judge.add_argument("--model-name", help="Judge model name (defaults to OPENROUTER_MODEL env var)")
    
    # 4. Aggregate command
    parser_agg = subparsers.add_parser(
        "aggregate", 
        help="Aggregate results into a CSV file (question | answer | logit_on_exit_layer | hidden_state_n | is_hallucination)"
    )
    parser_agg.add_argument("--output-dir", default="results", help="Directory containing generated YAML results")
    parser_agg.add_argument("--csv-path", default="results/aggregated_results.csv", help="Path to the output CSV file")
    
    # 5. Help command
    parser_help = subparsers.add_argument = subparsers.add_parser(
        "help",
        help="Show help message and exit"
    )
    
    return parser.parse_args(), parser
