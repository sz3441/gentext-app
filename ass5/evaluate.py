import torch
import gc
import os
import json
import matplotlib.pyplot as plt

from model import load_model
from reward import reward_function
from datasets import load_dataset

squad = load_dataset("rajpurkar/squad")
eval_raw = squad["validation"].shuffle(seed=42).select(range(40))

def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nRespond in the format: The answer is [answer].\nAnswer:"

def generate_answer(model, tokenizer, context, question):
    device = next(model.parameters()).device
    prompt = build_prompt(context, question)
    inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=25,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]

    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

def evaluate_model(model_path):
    model, tokenizer = load_model(model_path)
    model.eval()

    rewards = []
    correct = 0
    prefix_count = 0
    ending_count = 0
    format_count = 0

    for i, sample in enumerate(eval_raw):
        response = generate_answer(model, tokenizer, sample["context"], sample["question"])
        references = sample["answers"]["text"]
        reward = reward_function(response, references)
        rewards.append(reward)

        text = response.strip().lower()
        has_prefix = text.startswith("the answer is ")
        has_ending = text.endswith(".")

        prefix_count += int(has_prefix)
        ending_count += int(has_ending)
        format_count += int(has_prefix and has_ending)

        answer = text.removeprefix("the answer is ").rstrip(".").strip()
        is_correct = any(answer == ref.lower().rstrip(".").strip() for ref in references)
        correct += int(is_correct)

        print(f"\nSample {i + 1}")
        print("Question:", sample["question"])
        print("Reference:", references)
        print("Prediction:", response)
        print("Reward:", reward)

    n = len(eval_raw)

    metrics = {
        "Exact Match": correct / n,
        "Prefix Rate": prefix_count / n,
        "Ending Rate": ending_count / n,
        "Format Compliance": format_count / n,
        "Average Reward": sum(rewards) / n
    }

    del model, tokenizer
    gc.collect()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return metrics

model_paths = {
    "SFT": "./checkpoints/sft_model",
    "RL V1": "./checkpoints/rl_model",
    "RL V2": "./checkpoints/rl_model_v2",
    "RL V3": "./checkpoints/rl_model_v3"
}

results = {}

for name, path in model_paths.items():
    if not os.path.isfile(os.path.join(path, "config.json")):
        print(f"\nSkipping {name}: checkpoint not found.")
        continue

    print(f"\n========== {name} MODEL ==========")
    results[name] = evaluate_model(path)

if not results:
    raise RuntimeError("No model checkpoints found.")

print("\n========== FINAL COMPARISON ==========")

for metric in results[next(iter(results))]:
    print(f"\n{metric}:")

    for name, result in results.items():
        print(f"{name}: {result[metric]:.4f}")

os.makedirs("results", exist_ok=True)

with open("results/evaluation_results.json", "w") as f:
    json.dump(results, f, indent=4)

# Plot model comparison
plot_metrics = ["Exact Match", "Prefix Rate", "Ending Rate", "Format Compliance"]

for metric in plot_metrics:
    names = list(results.keys())
    values = [results[name][metric] * 100 for name in names]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, values)
    plt.bar_label(bars, fmt="%.1f%%")
    plt.ylabel("Percentage (%)")
    plt.title(metric)
    plt.ylim(0, 110)
    plt.tight_layout()

    filename = metric.lower().replace(" ", "_")
    plt.savefig(f"results/{filename}.png", dpi=300)
    plt.close()

print("\nEvaluation results saved.")