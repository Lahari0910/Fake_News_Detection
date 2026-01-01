import pandas as pd

# Try reading only first 5 rows
fake = pd.read_csv("Fake.csv", nrows=5)
true = pd.read_csv("True.csv", nrows=5)

print("Fake sample:\n", fake.head())
print("True sample:\n", true.head())
