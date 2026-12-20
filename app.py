import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import zipfile
import os
import tempfile
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Conv1D, MaxPooling1D

# --- Page Configuration ---
st.set_page_config(
    page_title="Brain Tumor MRI Classification",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Machine Learning-Based Brain Tumor Classification")
st.markdown("""
**Algorithms:** Convolutional Neural Network (CNN), Random Forest (RF), Support Vector Machine (SVM)  
**Expected Output:** Classification of brain MRI scans into relevant tumor categories or normal cases.  
**Application:** Medical image analysis and decision-support research.
""")
st.warning("⚠️ **Disclaimer:** This application is strictly for academic and decision-support research. It is not a certified medical diagnostic tool.")

# --- Helper Functions ---
IMG_SIZE = 64
CLASSES = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

def extract_image_features(img_array):
    """Extracts flattened grayscale and color histogram features for RF and SVM."""
    resized = cv2.resize(img_array, (32, 32))
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).flatten()
    hist = cv2.calcHist([resized], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
    return np.concatenate([gray, hist])

def build_2d_cnn(input_shape, num_classes):
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_1d_cnn(input_shape, num_classes):
    model = Sequential([
        Conv1D(32, kernel_size=2, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def generate_synthetic_mri(class_idx):
    """Generates synthetic MRI-like brain scan patterns for live demo testing."""
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    # Draw skull/brain ellipse
    cv2.ellipse(img, (32, 32), (24, 28), 0, 0, 360, (120, 120, 120), -1)
    cv2.ellipse(img, (32, 32), (20, 24), 0, 0, 360, (80, 80, 80), -1)
    # Add noise
    noise = np.random.normal(0, 10, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add distinct synthetic anomalies based on class
    if class_idx == 0:   # Glioma (irregular bright mass)
        cv2.circle(img, (24, 24), 6, (230, 230, 230), -1)
    elif class_idx == 1: # Meningioma (edge mass)
        cv2.circle(img, (46, 30), 5, (210, 210, 210), -1)
    elif class_idx == 2: # Pituitary (center base mass)
        cv2.circle(img, (32, 42), 4, (240, 240, 240), -1)
    # class_idx == 3 is No Tumor
    return img

def display_evaluation(y_true, preds_dict, class_names):
    st.subheader("📊 Model Performance Comparison")
    cols = st.columns(len(preds_dict))
    
    metrics_summary = []
    for idx, (model_name, y_pred) in enumerate(preds_dict.items()):
        acc = accuracy_score(y_true, y_pred)
        metrics_summary.append({"Algorithm": model_name, "Accuracy": f"{acc*100:.2f}%"})
        with cols[idx]:
            st.metric(label=f"{model_name} Accuracy", value=f"{acc*100:.2f}%")
            fig, ax = plt.subplots(figsize=(4, 3))
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
            ax.set_title(f"{model_name} CM")
            ax.set_ylabel("Actual")
            ax.set_xlabel("Predicted")
            st.pyplot(fig)

    st.table(pd.DataFrame(metrics_summary))

# --- Sidebar: Input Mode Selection ---
st.sidebar.header("⚙️ Input Configuration")
input_mode = st.sidebar.radio(
    "Select Dataset Input Form:",
    ("1. Image Dataset (ZIP / Single MRI)", 
     "2. Numerical Dataset (CSV Radiomics)", 
     "3. Live Dataset (Real-Time Stream / Demo)")
)

# ==============================================================================
# MODE 1: IMAGE DATASET
# ==============================================================================
if input_mode == "1. Image Dataset (ZIP / Single MRI)":
    st.header("🖼️ Image Dataset Input")
    st.info("Upload a **ZIP file** containing subfolders named after tumor classes (e.g., `Glioma/`, `Meningioma/`, `Pituitary/`, `No_Tumor/`) to train & evaluate all 3 models, OR upload a **single MRI image** for instant prediction.")
    
    upload_type = st.radio("Choose Image Upload Type:", ["ZIP Dataset (Batch Train & Evaluate)", "Single MRI Image (Inference)"])
    
    if upload_type == "ZIP Dataset (Batch Train & Evaluate)":
        uploaded_zip = st.file_uploader("Upload MRI Dataset (.zip)", type=["zip"])
        if uploaded_zip and st.button("Train & Evaluate Models"):
            with st.spinner("Extracting images and training CNN, Random Forest, and SVM..."):
                with tempfile.TemporaryDirectory() as tmpdir:
                    with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
                        zip_ref.extractall(tmpdir)
                    
                    X_img, X_feat, y_labels = [], [], []
                    class_names = []
                    
                    for root, dirs, files in os.walk(tmpdir):
                        img_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        if img_files:
                            label_name = os.path.basename(root)
                            if label_name not in class_names:
                                class_names.append(label_name)
                            label_idx = class_names.index(label_name)
                            
                            for file in img_files:
                                img_path = os.path.join(root, file)
                                img = cv2.imread(img_path)
                                if img is not None:
                                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                    X_img.append(cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)) / 255.0)
                                    X_feat.append(extract_image_features(img_rgb))
                                    y_labels.append(label_idx)
                    
                    if len(class_names) < 2:
                        st.error("Please ensure the ZIP contains at least 2 class folders with images.")
                    else:
                        X_img = np.array(X_img)
                        X_feat = np.array(X_feat)
                        y_labels = np.array(y_labels)
                        
                        X_img_tr, X_img_te, X_feat_tr, X_feat_te, y_tr, y_te = train_test_split(
                            X_img, X_feat, y_labels, test_size=0.25, random_state=42
                        )
                        
                        # 1. Random Forest
                        rf = RandomForestClassifier(n_estimators=100, random_state=42)
                        rf.fit(X_feat_tr, y_tr)
                        rf_preds = rf.predict(X_feat_te)
                        
                        # 2. SVM
                        scaler = StandardScaler()
                        X_feat_tr_sc = scaler.fit_transform(X_feat_tr)
                        X_feat_te_sc = scaler.transform(X_feat_te)
                        svm = SVC(kernel='rbf', probability=True, random_state=42)
                        svm.fit(X_feat_tr_sc, y_tr)
                        svm_preds = svm.predict(X_feat_te_sc)
                        
                        # 3. 2D CNN
                        cnn = build_2d_cnn((IMG_SIZE, IMG_SIZE, 3), len(class_names))
                        cnn.fit(X_img_tr, y_tr, epochs=8, batch_size=16, verbose=0)
                        cnn_preds = np.argmax(cnn.predict(X_img_te, verbose=0), axis=1)
                        
                        st.success(f"Processed {len(y_labels)} images across {len(class_names)} classes: {class_names}")
                        display_evaluation(y_te, {"CNN": cnn_preds, "Random Forest": rf_preds, "SVM": svm_preds}, class_names)

    else:
        uploaded_img = st.file_uploader("Upload Single Brain MRI Image", type=["png", "jpg", "jpeg"])
        if uploaded_img:
            image = Image.open(uploaded_img).convert("RGB")
            st.image(image, caption="Uploaded MRI Scan", width=250)
            
            if st.button("Classify MRI Scan"):
                with st.spinner("Running diagnostic models..."):
                    # Train quick baseline on synthetic reference data for standalone demo inference
                    X_syn_img = np.array([generate_synthetic_mri(i % 4) / 255.0 for i in range(120)])
                    X_syn_feat = np.array([extract_image_features((img * 255).astype(np.uint8)) for img in X_syn_img])
                    y_syn = np.array([i % 4 for i in range(120)])
                    
                    rf = RandomForestClassifier(n_estimators=50).fit(X_syn_feat, y_syn)
