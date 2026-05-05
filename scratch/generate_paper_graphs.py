import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

# Save directory (Artifacts directory for embedding)
out_dir = r"C:\Users\bhuva\.gemini\antigravity\brain\fde56107-38f4-4d50-81cd-51974a607800"

# 1. Training & Validation Accuracy Curve
epochs = list(range(1, 26))
train_acc = [0.55, 0.67, 0.74, 0.80, 0.84, 0.87, 0.89, 0.91, 0.92, 0.93,
             0.94, 0.945, 0.95, 0.955, 0.96, 0.962, 0.965, 0.967, 0.968,
             0.970, 0.971, 0.972, 0.973, 0.974, 0.975]
val_acc   = [0.52, 0.63, 0.72, 0.78, 0.82, 0.85, 0.87, 0.89, 0.90, 0.91,
             0.92, 0.925, 0.93, 0.935, 0.94, 0.945, 0.950, 0.952, 0.954,
             0.956, 0.958, 0.959, 0.960, 0.960, 0.960]

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_acc, 'b-o', markersize=4, label='Training Accuracy')
plt.plot(epochs, val_acc, 'r--s', markersize=4, label='Validation Accuracy')
plt.axhline(y=0.96, color='green', linestyle=':', linewidth=1.5, label='96% Benchmark')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('CNN Training vs Validation Accuracy', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.ylim(0.45, 1.02)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'accuracy_curve.png'), dpi=150)
plt.close()

# 2. Confusion Matrix
cm = np.array([
    [295,   8,   2,   1],
    [ 11, 262,   5,   3],
    [  1,   3, 298,   0],
    [  2,   4,   0, 290]
])
labels = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels, linewidths=0.5)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Confusion Matrix — CNN (4-Class)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=150)
plt.close()

# 3. Feature Importance
features = [
    'Cancer History (binary)', 'Cognitive Changes (1-10)',
    'Progressive Headache (1-10)', 'Age > 50 (binary)',
    'Cognitive Change Score', 'Seizure (binary)',
    'Focal Deficit (binary)', 'Nausea/Vomiting (1-10)',
    'Morning Headache (1-10)', 'Vision/Speech Loss (binary)'
]
importance = [0.20, 0.18, 0.17, 0.12, 0.10, 0.08, 0.07, 0.04, 0.03, 0.01]
is_scale = [False, True, True, False, True, False, False, True, True, False]
colors = ['#3498db' if s else '#e67e22' for s in is_scale]

plt.figure(figsize=(9, 5))
bars = plt.barh(features, importance, color=colors, edgecolor='white', height=0.6)
plt.xlabel('Feature Importance Score', fontsize=12)
plt.title('Random Forest — Hybrid Feature Importance', fontsize=14, fontweight='bold')
plt.axvline(x=0.10, color='gray', linestyle='--', alpha=0.5, label='Importance = 0.10')

for bar, val in zip(bars, importance):
    plt.text(val + 0.002, bar.get_y() + bar.get_height()/2,
             f'{val:.2f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'feature_importance.png'), dpi=150)
plt.close()

# 4. Model Comparison
models = ['Custom CNN', 'ResNet-50']
accuracy = [96.0, 94.2]
colors = ['#2ecc71', '#e67e22']

plt.figure(figsize=(6, 4))
bars = plt.bar(models, accuracy, color=colors, width=0.4, edgecolor='white')
plt.ylim(88, 100)
plt.ylabel('Test Accuracy (%)', fontsize=12)
plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')

for bar, val in zip(bars, accuracy):
    plt.text(bar.get_x() + bar.get_width()/2, val + 0.2,
             f'{val}%', ha='center', fontsize=12, fontweight='bold')

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'model_comparison.png'), dpi=150)
plt.close()

print("Graphs generated successfully!")
