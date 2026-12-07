import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model import load_model, device
from reward import reward_function

app = FastAPI(title="Assignment 5 - RL Language Model")

model, tokenizer = load_model("./checkpoints/rl_model_v3")
model.eval()

class QuestionRequest(BaseModel):
    context: str
    question: str
    reference_answers: list[str] = []

def build_prompt(context, question):
    return f"Context: {context}\nQuestion: {question}\nRespond in the format: The answer is [answer].\nAnswer:"

@app.get("/")
def home():
    return {"message": "GPT-2 RL model is running", "device": str(device)}

@app.post("/predict")
def predict(request: QuestionRequest):
    prompt = build_prompt(request.context, request.question)
    inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True).to(device)

    if inputs["input_ids"].shape[1] + 25 > model.config.n_positions:
        raise HTTPException(status_code=400, detail="Input is too long.")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=25,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    text = response.lower()
    has_prefix = text.startswith("the answer is ")
    has_ending = text.endswith(".")

    return {
        "question": request.question,
        "response": response,
        "prefix_correct": has_prefix,
        "ending_correct": has_ending,
        "format_compliance": has_prefix and has_ending,
        "reward": reward_function(response, request.reference_answers) if request.reference_answers else None
    }