import pandas as pd

# Load datasets (read all rows, not just 5000)
fake = pd.read_csv("Fake.csv", encoding="utf-8")
true = pd.read_csv("True.csv", encoding="utf-8")

# Add labels
fake["label"] = 0   # 0 = Fake
true["label"] = 1   # 1 = Real

# Keep only the text column and label
fake = fake[["text", "label"]]
true = true[["text", "label"]]

# Merge datasets
dataset = pd.concat([fake, true], ignore_index=True)

# Shuffle the dataset to mix fake and real
dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

# Save as dataset.csv
dataset.to_csv("dataset.csv", index=False)

print("✅ dataset.csv created successfully with", len(dataset), "rows")
print(dataset.head())
