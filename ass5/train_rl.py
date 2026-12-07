import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import json

from model import load_model, device
from reward import reward_function
from datasets import load_dataset

QUICK_RUN = True
N_EPISODES = 100 if QUICK_RUN else 500
N_TRAIN = 400 if QUICK_RUN else 4000
LEARNING_RATE = 5e-5
MAX_NEW_TOKENS = 25
MAX_LEN = 256
SEED = 42
CHECKPOINT_INTERVAL = 25
SAVE_PATH = "./checkpoints/rl_model_v3"

torch.manual_seed(SEED)

model, tokenizer = load_model("./checkpoints/sft_model")
model.config.use_cache = False
model.eval()

# Freeze model parameters
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the final two transformer blocks
for block in model.transformer.h[-2:]:
    for param in block.parameters():
        param.requires_grad = True

for param in model.transformer.ln_f.parameters():
    param.requires_grad = True

trainable_params = [p for p in model.parameters() if p.requires_grad]
total_params = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in trainable_params)

print("Device:", device)
print("Total parameters:", total_params)
print("Trainable parameters:", n_trainable)
print(f"Trainable percentage: {100 * n_trainable / total_params:.2f}%")

squad = load_dataset("rajpurkar/squad")
train_raw = squad["train"].shuffle(seed=SEED).select(range(N_TRAIN))

optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)
os.makedirs("results", exist_ok=True)

def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nRespond in the format: The answer is [answer].\nAnswer:"

def generate_response(context, question):
    prompt = build_prompt(context, question)
    inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True).to(device)
    prompt_length = inputs["input_ids"].shape[1]

    if prompt_length + MAX_NEW_TOKENS > MAX_LEN:
        return None

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_ids = output_ids[:, prompt_length:]
    response = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

    return response, output_ids, prompt_length

def get_log_probs(output_ids, prompt_length):
    attention_mask = torch.ones_like(output_ids)
    outputs = model(input_ids=output_ids, attention_mask=attention_mask, use_cache=False)

    logits = outputs.logits[:, prompt_length - 1:-1, :]
    target_ids = output_ids[:, prompt_length:]
    log_probs = F.log_softmax(logits, dim=-1)

    return log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

def moving_average(values, window=10):
    return [
        sum(values[max(0, i-window+1):i+1]) / len(values[max(0, i-window+1):i+1])
        for i in range(len(values))
    ]

def save_history(rewards, losses, prefix_history, format_history):
    history = {
        "rewards": rewards,
        "losses": losses,
        "prefix_history": prefix_history,
        "format_history": format_history
    }

    with open("results/rl_history_v3.json", "w") as f:
        json.dump(history, f, indent=4)

def train_rl(model, train_raw, optimizer, n_episodes):
    rewards = []
    losses = []
    prefix_history = []
    format_history = []
    episode = 0

    for sample in train_raw:
        if episode >= n_episodes:
            break

        result = generate_response(sample["context"], sample["question"])

        if result is None:
            continue

        response, output_ids, prompt_length = result
        references = sample["answers"]["text"]
        reward = reward_function(response, references)

        optimizer.zero_grad(set_to_none=True)
        token_log_probs = get_log_probs(output_ids, prompt_length)

        # REINFORCE with moving-average baseline
        baseline = sum(rewards[-20:]) / len(rewards[-20:]) if rewards else 0.0
        advantage = reward - baseline
        loss = -advantage * token_log_probs.sum()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        loss_value = loss.item()
        optimizer.zero_grad(set_to_none=True)

        text = response.strip().lower()
        has_prefix = text.startswith("the answer is ")
        has_ending = text.endswith(".")

        rewards.append(reward)
        losses.append(loss_value)
        prefix_history.append(int(has_prefix))
        format_history.append(int(has_prefix and has_ending))

        episode += 1

        if episode % 10 == 0 or episode == 1:
            avg_reward = sum(rewards[-10:]) / len(rewards[-10:])
            recent_prefix = sum(prefix_history[-20:]) / len(prefix_history[-20:])
            recent_format = sum(format_history[-20:]) / len(format_history[-20:])

            print(f"Episode {episode}/{n_episodes}, Reward: {reward:.2f}, Average Reward: {avg_reward:.2f}, Loss: {loss_value:.4f}")
            print("Response:", response)
            print("Reference:", references)
            print(f"Baseline: {baseline:.4f}")
            print(f"Advantage: {advantage:.4f}")
            print(f"Recent prefix rate: {recent_prefix:.2%}")
            print(f"Recent format compliance: {recent_format:.2%}\n")

        # Release unused tensors
        del loss, token_log_probs, output_ids, result

        if episode % 10 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        # Save intermediate checkpoints
        if episode % CHECKPOINT_INTERVAL == 0:
            checkpoint_path = f"./checkpoints/rl_v3_episode_{episode}"
            model.save_pretrained(checkpoint_path)
            tokenizer.save_pretrained(checkpoint_path)
            save_history(rewards, losses, prefix_history, format_history)
            print("Intermediate checkpoint saved:", checkpoint_path)

    return rewards, losses, prefix_history, format_history

rewards, losses, prefix_history, format_history = train_rl(model, train_raw, optimizer, N_EPISODES)

if not rewards:
    raise RuntimeError("No valid training episodes completed.")

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
save_history(rewards, losses, prefix_history, format_history)

print("\nRL model saved.")
print("Completed episodes:", len(rewards))
print("Average reward:", sum(rewards) / len(rewards))
print("Overall prefix rate:", sum(prefix_history) / len(prefix_history))
print("Overall format compliance:", sum(format_history) / len(format_history))
print("Recent prefix rate:", sum(prefix_history[-20:]) / len(prefix_history[-20:]))
print("Recent format compliance:", sum(format_history[-20:]) / len(format_history[-20:]))

# Plot reward curve
episodes = range(1, len(rewards) + 1)

plt.figure(figsize=(10, 5))
plt.plot(episodes, rewards, alpha=0.4, label="Episode Reward")
plt.plot(episodes, moving_average(rewards), linewidth=2, label="Moving Average Reward")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("RL V3 Training Reward")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/rl_reward_curve_v3.png", dpi=300)
plt.close()

# Plot format compliance
plt.figure(figsize=(10, 5))
plt.plot(episodes, moving_average(format_history), label="Format Compliance")
plt.xlabel("Episode")
plt.ylabel("Format Compliance Rate")
plt.title("RL V3 Response Format Compliance")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/rl_format_curve_v3.png", dpi=300)
plt.close()

print("Reward curve saved.")
print("Format compliance curve saved.")
print("Training completed.")