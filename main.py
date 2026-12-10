
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# --------------------------------------------------
# 1. Setup
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)

print("=" * 65)
print("EFFECT OF HIDDEN LAYERS AND HYPERPARAMETERS ON ANN PERFORMANCE")
print("=" * 65)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

data = load_breast_cancer()
X = data.data
y = data.target

print("\nDataset loaded successfully!")
print("Dataset shape:", X.shape)
print("Features:", len(data.feature_names))
print("Classes:", data.target_names)

# --------------------------------------------------
# 3. Split and scale dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# 4. Define ANN configurations
# --------------------------------------------------

configs = [
    {
        "name": "1 Hidden Layer",
        "layers": [32],
        "learning_rate": 0.001,
        "batch_size": 32,
        "dropout": 0.0
    },
    {
        "name": "2 Hidden Layers",
        "layers": [64, 32],
        "learning_rate": 0.001,
        "batch_size": 32,
        "dropout": 0.0
    },
    {
        "name": "3 Hidden Layers",
        "layers": [64, 32, 16],
        "learning_rate": 0.001,
        "batch_size": 32,
        "dropout": 0.0
    },
    {
        "name": "High Learning Rate",
        "layers": [64, 32],
        "learning_rate": 0.01,
        "batch_size": 32,
        "dropout": 0.0
    },
    {
        "name": "Small Batch Size",
        "layers": [64, 32],
        "learning_rate": 0.001,
        "batch_size": 16,
        "dropout": 0.0
    },
    {
        "name": "With Dropout",
        "layers": [64, 32],
        "learning_rate": 0.001,
        "batch_size": 32,
        "dropout": 0.2
    },
    {
        "name": "Low Neuron Count",
        "layers": [16, 8],
        "learning_rate": 0.001,
        "batch_size": 32,
        "dropout": 0.0
    }
]

# --------------------------------------------------
# 5. Train and evaluate each configuration
# --------------------------------------------------

results = []
histories = {}
best_accuracy = -1
best_model = None
best_config = None

for index, config in enumerate(configs):

    print("\n" + "-" * 65)
    print("Training:", config["name"])
    print("-" * 65)

    tf.keras.backend.clear_session()
    tf.random.set_seed(42)

    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))

    for neurons in config["layers"]:
        model.add(Dense(neurons, activation="relu"))

        if config["dropout"] > 0:
            model.add(Dropout(config["dropout"]))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    start_time = time.time()

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=config["batch_size"],
        callbacks=[early_stop],
        verbose=0
    )

    training_time = time.time() - start_time

    test_loss, test_accuracy = model.evaluate(
        X_test, y_test, verbose=0
    )

    y_probability = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_probability >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    histories[config["name"]] = history.history

    result = {
        "Configuration": config["name"],
        "Hidden Layers": len(config["layers"]),
        "Neurons": str(config["layers"]),
        "Learning Rate": config["learning_rate"],
        "Batch Size": config["batch_size"],
        "Dropout": config["dropout"],
        "Epochs Trained": len(history.history["loss"]),
        "Test Accuracy": accuracy,
        "Test Loss": test_loss,
        "Training Time (seconds)": training_time
    }

    results.append(result)

    print("Test Accuracy:", f"{accuracy * 100:.2f}%")
    print("Test Loss:", f"{test_loss:.4f}")
    print("Training Time:", f"{training_time:.2f} seconds")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_config = config
        best_y_pred = y_pred.copy()

# --------------------------------------------------
# 6. Save comparison results
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df.to_csv("outputs/hyperparameter_comparison.csv", index=False)

print("\n" + "=" * 65)
print("HYPERPARAMETER COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))

# --------------------------------------------------
# 7. Save best model
# --------------------------------------------------

best_model.save("models/best_ann_model.keras")
import joblib
joblib.dump(scaler, "models/standard_scaler.pkl")

# --------------------------------------------------
# 8. Best model classification report
# --------------------------------------------------

report = classification_report(
    y_test,
    best_y_pred,
    target_names=data.target_names
)

print("\nBest Configuration:", best_config["name"])
print("\nClassification Report:")
print(report)

with open("outputs/classification_report.txt", "w") as f:
    f.write("BEST ANN CONFIGURATION\n")
    f.write(str(best_config) + "\n\n")
    f.write(report)

# --------------------------------------------------
# 9. Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, best_y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=data.target_names,
    yticklabels=data.target_names
)
plt.title("Best ANN Model - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

# --------------------------------------------------
# 10. Accuracy comparison graph
# --------------------------------------------------

plt.figure(figsize=(11, 6))
sns.barplot(
    data=results_df,
    x="Configuration",
    y="Test Accuracy"
)
plt.title("ANN Hyperparameter Accuracy Comparison")
plt.xlabel("ANN Configuration")
plt.ylabel("Test Accuracy")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("outputs/accuracy_comparison.png", dpi=300)
plt.close()

# --------------------------------------------------
# 11. Loss comparison graph
# --------------------------------------------------

plt.figure(figsize=(11, 6))
sns.barplot(
    data=results_df,
    x="Configuration",
    y="Test Loss"
)
plt.title("ANN Hyperparameter Loss Comparison")
plt.xlabel("ANN Configuration")
plt.ylabel("Test Loss")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("outputs/loss_comparison.png", dpi=300)
plt.close()

# --------------------------------------------------
# 12. Training and validation accuracy curves
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for name, history in histories.items():
    plt.plot(history["val_accuracy"], label=name)

plt.title("Validation Accuracy Across ANN Configurations")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend(fontsize=8)
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/validation_accuracy_curves.png", dpi=300)
plt.close()

# --------------------------------------------------
# 13. Save final metrics
# --------------------------------------------------

with open("outputs/metrics.txt", "w") as f:
    f.write("ANN HYPERPARAMETER EXPERIMENT RESULTS\n")
    f.write("=" * 50 + "\n")
    f.write(f"Best Configuration: {best_config['name']}\n")
    f.write(f"Best Test Accuracy: {best_accuracy * 100:.2f}%\n")
    f.write(f"Best Test Loss: {results_df.loc[results_df['Test Accuracy'].idxmax(), 'Test Loss']:.4f}\n\n")
    f.write(results_df.to_string(index=False))

# --------------------------------------------------
# 14. Final output
# --------------------------------------------------

print("\nBest Configuration:", best_config["name"])
print(f"Best Test Accuracy: {best_accuracy * 100:.2f}%")
print("\nModel and scaler saved successfully!")

print("\nGenerated output files:")
for filename in os.listdir("outputs"):
    print("-", filename)

print("\nEXPERIMENT 5 COMPLETED SUCCESSFULLY!")
