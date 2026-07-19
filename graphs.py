import matplotlib.pyplot as plt

# ===============================
# Metrics
# ===============================

bleu = 0.1476

rouge = {
    "ROUGE-1": 0.5150,
    "ROUGE-2": 0.2768,
    "ROUGE-L": 0.4592
}

bert = {
    "Precision": 0.9248,
    "Recall": 0.9314,
    "F1": 0.9280
}

overall = {
    "BLEU": bleu,
    "ROUGE-1": rouge["ROUGE-1"],
    "ROUGE-2": rouge["ROUGE-2"],
    "ROUGE-L": rouge["ROUGE-L"],
    "BERT P": bert["Precision"],
    "BERT R": bert["Recall"],
    "BERT F1": bert["F1"]
}

# ============================================
# Create One Figure containing all graphs
# ============================================

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# -------------------------------
# Graph 1
# -------------------------------

axs[0,0].bar(overall.keys(), overall.values())
axs[0,0].set_title("Overall Evaluation Metrics")
axs[0,0].set_ylim(0,1)

for i,v in enumerate(overall.values()):
    axs[0,0].text(i, v+0.02, f"{v:.3f}", ha="center")

# -------------------------------
# Graph 2
# -------------------------------

axs[0,1].bar(rouge.keys(), rouge.values())
axs[0,1].set_title("ROUGE Scores")
axs[0,1].set_ylim(0,1)

for i,v in enumerate(rouge.values()):
    axs[0,1].text(i, v+0.02, f"{v:.3f}", ha="center")

# -------------------------------
# Graph 3
# -------------------------------

axs[1,0].bar(bert.keys(), bert.values())
axs[1,0].set_title("BERTScore")
axs[1,0].set_ylim(0,1)

for i,v in enumerate(bert.values()):
    axs[1,0].text(i, v+0.02, f"{v:.3f}", ha="center")

# -------------------------------
# Graph 4
# -------------------------------

axs[1,1].pie(
    [bert["F1"], 1-bert["F1"]],
    labels=["Correct Semantic Match","Remaining"],
    autopct="%1.1f%%",
    startangle=90
)

axs[1,1].set_title("Semantic Performance")

# ============================================

plt.suptitle(
    "Performance Evaluation of Business Chatbot using Qwen2.5",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0,0,1,0.96])

plt.savefig("Business_Chatbot_Evaluation-1.png", dpi=300)

plt.show()

print("Graph saved successfully!")
print("File: Business_Chatbot_Evaluation.png")