import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# Load Predictions
# ==============================

df = pd.read_csv("predictions-1.csv")

# Sample Numbers
samples = list(range(1, len(df)+1))

# Scores
bleu = df["BLEU"]
rouge1 = df["ROUGE-1"]
rouge2 = df["ROUGE-2"]
rougel = df["ROUGE-L"]

# ==============================
# Create Figure
# ==============================

plt.figure(figsize=(14,7))

plt.plot(samples, bleu, marker='o', label="BLEU")
plt.plot(samples, rouge1, marker='o', label="ROUGE-1")
plt.plot(samples, rouge2, marker='o', label="ROUGE-2")
plt.plot(samples, rougel, marker='o', label="ROUGE-L")

plt.title("Prediction Quality Across Test Samples", fontsize=16, fontweight="bold")
plt.xlabel("Test Sample Number")
plt.ylabel("Score")
plt.xticks(samples)
plt.ylim(0,1)

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.savefig("Prediction_Quality_Analysis.png", dpi=300)

plt.show()

print("Graph Saved Successfully!")