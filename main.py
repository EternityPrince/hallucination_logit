import os
import sys
import argparse
from dotenv import load_dotenv
from inference import run_local_inference, run_judge_evaluation, aggregate_data_to_csv

def main():
    load_dotenv()
    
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
    
    args = parser.parse_args()
    
    if args.command == "pipeline":
        print("\n=== STEP 1: Running Local Response Generation ===")
        results = run_local_inference(
            prompts_file=args.prompts,
            output_dir=args.output_dir,
            model_path=args.model_path,
            max_tokens=args.max_tokens
        )
        
        print("\n=== STEP 2: Running Hallucination Judge Evaluation ===")
        api_key = os.getenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
        has_api_key = api_key and api_key != "your_openrouter_api_key_here"
        
        if args.judge_provider == "cloud" and not has_api_key:
            print("\n[Warning] OpenRouter API key is not configured. Skipping LLM Judge evaluation.")
            print("To run the LLM Judge, please set your OPENROUTER_API_KEY in .env, or use --judge-provider local.")
        else:
            run_judge_evaluation(
                output_dir=args.output_dir,
                provider=args.judge_provider,
                model_name=args.judge_model or os.getenv("OPENROUTER_MODEL"),
                api_key=api_key
            )
            
        print("\n=== Pipeline Completed successfully! ===")
        
    elif args.command == "generate":
        print("\n=== Running Local Response Generation ===")
        run_local_inference(
            prompts_file=args.prompts,
            output_dir=args.output_dir,
            model_path=args.model_path,
            max_tokens=args.max_tokens
        )
        
    elif args.command == "judge":
        print("\n=== Running Hallucination Judge ===")
        api_key = os.getenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
        run_judge_evaluation(
            output_dir=args.output_dir,
            provider=args.provider,
            model_name=args.model_name or os.getenv("OPENROUTER_MODEL"),
            api_key=api_key
        )
        
    elif args.command == "aggregate":
        print("\n=== Aggregating Results ===")
        aggregate_data_to_csv(
            output_dir=args.output_dir,
            csv_path=args.csv_path
        )

if __name__ == "__main__":
    main()
