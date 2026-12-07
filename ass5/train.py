import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import load_model
from datasets import load_dataset
from transformers import get_linear_schedule_with_warmup



device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

QUICK_RUN = True
N_TRAIN = 200 if QUICK_RUN else 4000
N_EVAL = 40 if QUICK_RUN else 200
MAX_LEN = 384
BATCH_SIZE = 1
EPOCHS = 1 if QUICK_RUN else 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

squad = load_dataset("rajpurkar/squad")
train_raw = squad["train"].shuffle(seed=42).select(range(min(N_TRAIN, len(squad["train"]))))
eval_raw = squad["validation"].shuffle(seed=42).select(range(min(2 * N_EVAL, len(squad["validation"]))))

model, tokenizer = load_model()
model.gradient_checkpointing_enable()
model.config.use_cache = False

def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nAnswer:"

def encode_example(tokenizer, context, question, answer, max_len):
    """Token ids for prompt + answer, with labels = -100 on the prompt so only the answer is learned."""
    prompt_ids = tokenizer(build_prompt(context, question), add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None  # too long: skip
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }

def encode_split(tokenizer, rows):
    out = []
    for row in rows:
        ex = encode_example(tokenizer, row["context"], row["question"], row["answers"]["text"][0], MAX_LEN)
        if ex is not None:
            out.append(ex)
    return out

train_data = encode_split(tokenizer, train_raw)
eval_data = encode_split(tokenizer, eval_raw)

def make_collate(pad_id):
    """Pad a batch on the right; padding gets label -100 and attention mask 0."""

    def collate(batch):
        length = max(len(ex["input_ids"]) for ex in batch)
        input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), length), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
        for i, ex in enumerate(batch):
            n = len(ex["input_ids"])
            input_ids[i, :n] = torch.tensor(ex["input_ids"])
            labels[i, :n] = torch.tensor(ex["labels"])
            attention_mask[i, :n] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    return collate

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=make_collate(tokenizer.pad_token_id)
)

eval_loader = DataLoader(
    eval_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=make_collate(tokenizer.pad_token_id)
)

batch = next(iter(train_loader))
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_steps = EPOCHS * len(train_loader)
warmup_steps = int(WARMUP_RATIO * total_steps)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

def train_causal_lm(model, train_loader, optimizer, scheduler, epochs):
    train_losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(**batch)

            # Cross-entropy loss
            loss = outputs.loss

            # Backpropagation
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Update model parameters
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if (step + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs}, "
                    f"Step {step + 1}/{len(train_loader)}, "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        print(
            f"Epoch {epoch + 1}: "
            f"Average training loss = {avg_loss:.4f}"
        )

    return train_losses

train_losses = train_causal_lm(model, train_loader, optimizer, scheduler, EPOCHS)
SAVE_PATH = "./checkpoints/sft_model"
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print("SFT model saved.")