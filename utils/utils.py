import re
import torch 
from pathlib import Path
import os

def load_script(folder: str, K: int = None):
    total_files = sum(1 for item in os.scandir(folder) if item.is_file())

    scripts = []

    for i in range(total_files):
        path = Path(folder) / f"script{i+1}.txt"
        text = Path(path).read_text(encoding="utf-8").strip()

        #Split on punctuation (. ? !)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        num_gaps = len(sentences) - 1

        if K is None:
            budget = max(1, num_gaps // 3)
        else:
            budget = K

        script = {
            "text" : text, 
            "sentences" : sentences, 
            "num_gaps" : num_gaps, 
            "budget_K" : budget
        }

        scripts.append(script)

    return scripts

def save_policy(model, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    #Save the classification head
    torch.save(model.classifier.state_dict(), save_dir / "classifier.pt")

    if model.use_lora:
        model.backbone.save_pretrained(save_dir / "lora_adapter")

    print(f"Saved classification head + lora adapter to {save_dir}")

    return    