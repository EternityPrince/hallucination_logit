import os
import sys
from dotenv import load_dotenv
from inference import run_local_inference, run_judge_evaluation, aggregate_data_to_csv
from cli import parse_args

def main():
    load_dotenv()
    
    args, parser = parse_args()
    
    if args.command == "help":
        parser.print_help()
        sys.exit(0)
        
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

