# Digit Classifier Project

This project builds and compares multiple approaches to classify handwritten digits from the `sklearn` Digits dataset.

## Objectives

- Build a complete digit classification workflow from raw data to evaluation.
- Compare classical machine learning methods and a neural network baseline.
- Design a reusable preprocessing pipeline with both learned and handcrafted features.

## Main Steps

1. **`script1.py`**: Explore data, normalize inputs, build handcrafted features.
2. **`script2.py`**: Train and tune SVC pipeline (PCA + zones + Sobel).
3. **`script3.py`**: Train a compact Keras dense neural baseline.
4. **`rendu.py`**: Run final training/evaluation with the project pipeline.

## Key Results

- A full end-to-end classification workflow is implemented and reproducible.
- The project demonstrates two complementary approaches:
  - **Classical ML** with interpretable feature engineering and SVC tuning.
  - **Deep Learning** with a compact dense neural architecture.
- Multi-class strategy comparison (OvO vs OvR) is included for practical analysis.

### Model Performance
- SVC accuracy (train): **0.9993**
- SVC accuracy (test): **0.9778**
- Best cross-validation score (K-Fold): **0.9896**
- One-vs-One (OvO) test score: **0.9944**
- One-vs-Rest (OvR) test score: **0.9917**

## Libraries Used

- `numpy`
- `matplotlib`
- `scikit-learn`
- `scikit-image`
- `seaborn`
- `tensorflow`
- `keras`

## Files to Add for Testing

To test `rendu.py` with your own test set, add these files in the project root:

- `test_data.npy` (shape: `n_samples x 64`)
- `test_labels.npy` (shape: `n_samples`)

If these files are missing, `rendu.py` automatically creates an internal train/test split from `load_digits()`.

