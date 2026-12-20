import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")

# Drop unique identifier (and stray index column if present)
drop_cols = [c for c in ["CustomerID", "Unnamed: 0"] if c in df.columns]
df.drop(columns=drop_cols, inplace=True)

# Clean duplicates and known category typos
df.drop_duplicates(inplace=True)
df["Gender"] = df["Gender"].replace({"Fe male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# NOTE: Categorical columns are intentionally left as raw strings.
# The training pipeline one-hot-encodes them, and the Streamlit app also sends
# raw string values. Encoding them here (e.g. LabelEncoder) would make training
# and serving use different representations, silently breaking predictions.

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) purchase ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save split datasets into the data folder for the training script
Xtrain.to_csv("tourism_project/data/Xtrain.csv", index=False)
Xtest.to_csv("tourism_project/data/Xtest.csv", index=False)
ytrain.to_csv("tourism_project/data/ytrain.csv", index=False)
ytest.to_csv("tourism_project/data/ytest.csv", index=False)

print("Data preparation complete.")
print(f"Xtrain: {Xtrain.shape}, Xtest: {Xtest.shape}")
