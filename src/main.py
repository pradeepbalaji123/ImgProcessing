import os
import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.preprocessing import (
    downsample,
    upsample_pyramid,
    upsample_interpolation,
    quantize,
    gaussian_filter,
    median_filter,
    laplacian_sharpen,
    low_pass_filter,
    high_pass_filter,
    band_pass_filter,
    gaussian_pyramid,
    laplacian_pyramid,
    wavelet_analysis,
    jpeg_compress,
    canny_edges,
    threshold_segmentation,
    extract_features,
    apply_pca
)
from src.classification import (
    train_models,
    evaluate_models,
    plot_comparison,
    plot_pca_clusters,
    plot_decision_boundary
)
# =====================================================
# LOAD DATASET
# =====================================================
DATA_PATH = "data"
images = []
labels = []
for label in os.listdir(DATA_PATH):
    class_path = os.path.join(DATA_PATH, label)
    if not os.path.isdir(class_path):
        continue
    for file in os.listdir(class_path):
        img_path = os.path.join(class_path, file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (256,256))
        images.append(img)
        labels.append(label)
images = np.array(images)
labels = np.array(labels)
print("Dataset Loaded:", images.shape)
# =====================================================
# DOCUMENTATION VISUALIZATION (ONLY ONE SAMPLE IMAGE)
# =====================================================
sample = images[0]
gray_sample = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
print("Running visualization on one sample image...")
downsample(sample)
upsample_pyramid(sample)
upsample_interpolation(sample)
quantize(gray_sample)
gaussian_filter(sample)
median_filter(sample)
laplacian_sharpen(sample)
low_pass_filter(gray_sample)
high_pass_filter(gray_sample)
band_pass_filter(gray_sample)
gaussian_pyramid(sample)
laplacian_pyramid(sample)
wavelet_analysis(gray_sample)
jpeg_compress(sample)
canny_edges(gray_sample)
threshold_segmentation(gray_sample)
# =====================================================
# FEATURE EXTRACTION FOR ENTIRE DATASET
# =====================================================
print("Extracting HOG + histogram + texture features...")
X = []
for img in images:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat = extract_features(gray, img)
    X.append(feat)
X = np.array(X)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(labels)
print("Feature Matrix Shape:", X.shape)
# =====================================================
# TRAIN TEST SPLIT
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# =====================================================
# PCA REDUCTION
# =====================================================
print("Applying PCA reduction...")
X_train_pca, pca = apply_pca(X_train, n_components=2)
X_test_pca = pca.transform(X_test)
# =====================================================
# PCA VISUALIZATION
# =====================================================
plot_pca_clusters(X_train_pca, y_train)
scaler = StandardScaler()
X_train_pca = scaler.fit_transform(X_train_pca)
X_test_pca = scaler.transform(X_test_pca)
# =====================================================
# MODEL TRAINING
# =====================================================
models = train_models(X_train_pca, y_train)
# =====================================================
# DECISION BOUNDARY (SVM)
# =====================================================
plot_decision_boundary(
    models["SVM"],
    X_train_pca,
    y_train,
    "SVM Decision Boundary"
)
# =====================================================
# EVALUATION
# =====================================================
results = evaluate_models(models, X_test_pca, y_test)
# =====================================================
# MODEL COMPARISON
# =====================================================
plot_comparison(results)