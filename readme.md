
# Effect of Hidden Layers and Hyperparameters on ANN Performance

## Objective
To study how ANN architecture and hyperparameters affect classification performance using the Breast Cancer Wisconsin dataset.

## Dataset
- Dataset: Breast Cancer Wisconsin
- Total samples: 569
- Input features: 30
- Classes: Malignant and Benign

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn

## Experiments
Seven ANN configurations were compared by changing:
- Number of hidden layers
- Number of neurons
- Learning rate
- Batch size
- Dropout rate

## Comparison Results

| Configuration | Test Accuracy | Test Loss |
|---|---:|---:|
| 1 Hidden Layer | 96.49% | 0.0962 |
| 2 Hidden Layers | 94.74% | 0.1119 |
| 3 Hidden Layers | 95.61% | 0.1037 |
| High Learning Rate | 96.49% | 0.1440 |
| Small Batch Size | 94.74% | 0.1506 |
| With Dropout | 97.37% | 0.0930 |
| Low Neuron Count | 94.74% | 0.1191 |

## Best Configuration
- Hidden layers: 2
- Neurons: 64, 32
- Learning rate: 0.001
- Batch size: 32
- Dropout: 0.2
- Epochs trained: 51

## Best Model Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Malignant | 0.95 | 0.98 | 0.96 |
| Benign | 0.99 | 0.97 | 0.98 |

Test accuracy: 97.37%

## Output Files
- hyperparameter_comparison.csv
- classification_report.txt
- confusion_matrix.png
- accuracy_comparison.png
- loss_comparison.png
- validation_accuracy_curves.png
- metrics.txt

## Saved Models
- best_ann_model.keras
- standard_scaler.pkl

## Conclusion
The experiment demonstrated that ANN performance changes with network architecture and hyperparameter settings. Among the seven tested configurations, the model with two hidden layers and 0.2 dropout achieved the highest test accuracy of 97.37%.
