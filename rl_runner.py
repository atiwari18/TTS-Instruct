from transformers import AutoTokenizer
from models.qwen_classifer import QwenBinaryClassifier
from RL.grpo import GRPO
from utils.utils import load_script
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser("GRPO RL Synthetic RUN")

    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--save_dir", type=str, default="saved_policy/nov-28-2026-run-3")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--K", type=int, default=2)

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    model_name = args.model_name
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = QwenBinaryClassifier(model_name)
    grpo = GRPO()

    #Load Scipts
    

    grpo.train_synthetic(model, tokenizer, scripts, args.steps, args.group_size, args.lr, args.save_dir)

    grpo.evaluate_policy(model, tokenizer, script11, 30, args.save_dir)