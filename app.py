from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import gradio as gr
import re

# ----------------------------------------
# Load Model
# ----------------------------------------
MODEL_NAME = "likhitha7274/business-chatbot-qwen2.5"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

model.eval()

print("✅ Model Loaded Successfully!")

# ----------------------------------------
# Business Keywords
# ----------------------------------------
BUSINESS_KEYWORDS = [
    "business", "marketing", "finance", "financial",
    "accounting", "management", "manager",
    "entrepreneur", "entrepreneurship", "startup",
    "company", "organization", "economics", "economic",
    "investment", "investing", "stock",
    "sales", "selling", "customer", "consumer",
    "branding", "brand", "advertising", "promotion",
    "hr", "human resource", "employee",
    "leadership", "strategy", "strategic",
    "operations", "operation",
    "supply chain", "logistics",
    "retail", "commerce",
    "profit", "loss", "revenue",
    "swot", "pestle",
    "market", "pricing"
]

# ----------------------------------------
# Check Business Question
# ----------------------------------------
def is_business_question(text):
    text = text.lower()

    for keyword in BUSINESS_KEYWORDS:
        if keyword in text:
            return True

    return False


# ----------------------------------------
# Chat Function
# ----------------------------------------
def chatbot(message):

    if not message.strip():
        return "Please enter a question."

    # Reject non-business questions
    if not is_business_question(message):
        return (
            "❌ I am a Business AI Assistant.\n\n"
            "Please ask only business-related questions.\n\n"
            "Examples:\n"
            "• What is Marketing?\n"
            "• Explain SWOT Analysis.\n"
            "• What is Supply Chain Management?\n"
            "• What is Entrepreneurship?"
        )

    # -------------------------------
    # Chat Template (same as training)
    # -------------------------------
    messages = [
        {
            "role": "system",
            "content": "You are a helpful business assistant. Answer only business-related questions clearly and professionally."
        },
        {
            "role": "user",
            "content": message
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode only generated tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    # Remove citations like [1], [25]
    response = re.sub(r"\[\d+\]", "", response)

    # Remove special tokens
    response = response.replace("<|im_start|>", "")
    response = response.replace("<|im_end|>", "")

    # Remove extra spaces
    response = re.sub(r"\s+", " ", response).strip()

    if response == "":
        response = "Sorry, I couldn't generate a business-related response."

    return response


# ----------------------------------------
# Gradio Interface
# ----------------------------------------
demo = gr.Interface(
    fn=chatbot,

    inputs=gr.Textbox(
        lines=5,
        placeholder="Ask a business-related question..."
    ),

    outputs=gr.Textbox(
        lines=10,
        label="Business AI Response"
    ),

    title="📊 Business AI Chatbot",

    description="""
Business AI Assistant powered by Fine-tuned Qwen2.5 + LoRA.

Supported Topics:
• Marketing
• Finance
• Accounting
• HR Management
• Entrepreneurship
• Supply Chain
• Operations
• Business Strategy
• Economics
"""
)

if __name__ == "__main__":
    demo.launch()