import json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score

# =====================================================
# Load Model
# =====================================================

MODEL_NAME = "likhitha7274/business-chatbot-qwen2.5"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

model.eval()

print("✅ Model Loaded Successfully")


# =====================================================
# Generate Response
# =====================================================

def generate_answer(question):

    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "assistant" in response:
        response = response.split("assistant")[-1].strip()

    return response


# =====================================================
# Load Test Dataset
# =====================================================

with open("test_dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)


# =====================================================
# Evaluation
# =====================================================

smooth = SmoothingFunction().method1

rouge = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)

predictions = []
references = []

results = []

bleu_scores = []
rouge1_scores = []
rouge2_scores = []
rougel_scores = []

print("\nStarting Evaluation...\n")

for sample in dataset:

    question = sample["instruction"]

    reference = sample["output"]

    prediction = generate_answer(question)

    predictions.append(prediction)
    references.append(reference)

    # BLEU

    bleu = sentence_bleu(
        [reference.split()],
        prediction.split(),
        smoothing_function=smooth
    )

    bleu_scores.append(bleu)

    # ROUGE

    rouge_result = rouge.score(reference, prediction)

    rouge1 = rouge_result["rouge1"].fmeasure
    rouge2 = rouge_result["rouge2"].fmeasure
    rougel = rouge_result["rougeL"].fmeasure

    rouge1_scores.append(rouge1)
    rouge2_scores.append(rouge2)
    rougel_scores.append(rougel)

    results.append({
        "Question": question,
        "Reference": reference,
        "Prediction": prediction,
        "BLEU": bleu,
        "ROUGE-1": rouge1,
        "ROUGE-2": rouge2,
        "ROUGE-L": rougel
    })

    print("=" * 70)
    print("Question :", question)
    print("Reference:", reference)
    print("Prediction:", prediction)
    print()

print("\nCalculating BERTScore...")

P, R, F1 = score(
    predictions,
    references,
    lang="en",
    verbose=True
)

bert_precision = P.mean().item()
bert_recall = R.mean().item()
bert_f1 = F1.mean().item()

# =====================================================
# Overall Metrics
# =====================================================

avg_bleu = sum(bleu_scores) / len(bleu_scores)
avg_r1 = sum(rouge1_scores) / len(rouge1_scores)
avg_r2 = sum(rouge2_scores) / len(rouge2_scores)
avg_rl = sum(rougel_scores) / len(rougel_scores)

print("\n")
print("=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Average BLEU      : {avg_bleu:.4f}")
print(f"Average ROUGE-1   : {avg_r1:.4f}")
print(f"Average ROUGE-2   : {avg_r2:.4f}")
print(f"Average ROUGE-L   : {avg_rl:.4f}")

print(f"BERT Precision    : {bert_precision:.4f}")
print(f"BERT Recall       : {bert_recall:.4f}")
print(f"BERT F1           : {bert_f1:.4f}")

# =====================================================
# Save Results
# =====================================================

df = pd.DataFrame(results)

df.to_csv(
    "predictions-1.csv",
    index=False
)

with open("metrics-1.txt", "w") as f:

    f.write(f"Average BLEU      : {avg_bleu:.4f}\n")
    f.write(f"Average ROUGE-1   : {avg_r1:.4f}\n")
    f.write(f"Average ROUGE-2   : {avg_r2:.4f}\n")
    f.write(f"Average ROUGE-L   : {avg_rl:.4f}\n")

    f.write(f"BERT Precision    : {bert_precision:.4f}\n")
    f.write(f"BERT Recall       : {bert_recall:.4f}\n")
    f.write(f"BERT F1           : {bert_f1:.4f}\n")

print("\n✅ Evaluation Completed Successfully!")

print("Generated Files:")
print("  predictions-1.csv")
print("  metrics-1.txt")