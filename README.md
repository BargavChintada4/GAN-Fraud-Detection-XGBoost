# Credit Card Fraud Detection using GANs and XGBoost

This project demonstrates an effective approach to tackling extreme class imbalance in financial transaction data by using a **Generative Adversarial Network (GAN)** to synthesize new data for the minority class (fraudulent transactions). The newly augmented dataset is then used to train a high-performance **XGBoost** classifier.

![credit card fraud detection](https://www.thesslstore.com/blog/wp-content/uploads/2022/09/credit-card-fraud-detection-methods-banner.jpg)

## 🎯 Project Overview

The dataset used contains credit card transactions from European cardholders in September 2013. It is highly imbalanced, with fraudulent transactions accounting for only **0.172%** of the total. Standard classifiers trained on this data tend to ignore the minority class, leading to poor fraud detection.

This project implements a full end-to-end pipeline to address this challenge:
1.  **Data Preprocessing:** Normalizing the 'Time' and 'Amount' features.
2.  **Generative AI:** Building and training a GAN to learn the underlying distribution of the fraudulent transactions and generate realistic, synthetic fraud samples.
3.  **Data Augmentation:** Combining the original training data with the GAN-generated data to create a balanced dataset.
4.  **Model Training:** Training an XGBoost classifier on both the original (imbalanced) and the new (GAN-augmented) datasets.
5.  **Evaluation:** Rigorously comparing the model's performance to demonstrate the effectiveness of the GAN-based approach.

## ✨ Key Results

The primary goal was to improve the model's ability to correctly identify fraudulent transactions without incorrectly flagging legitimate ones. The results clearly show the powerful impact of using GANs for data augmentation.

* **Baseline (XGBoost on Imbalanced Data):**
    * **AUPRC:** 0.787
    * **Fraud F1-Score:** 0.83
* **Final Model (XGBoost on GAN-Augmented Data):**
    * **AUPRC:** **0.878** (+11.5% improvement)
    * **Fraud F1-Score:** **0.87**
    * **Precision:** 0.94 (Very few false alarms)
    * **Recall:** 0.82 (Caught 82% of all frauds)

By augmenting the training data with GAN-generated samples, we were able to build a more robust classifier that significantly outperformed the baseline.

## 🛠️ Technologies & Libraries

* Python 3.x
* Pandas & NumPy for data manipulation
* TensorFlow & Keras for building the GAN
* Scikit-learn for preprocessing and metrics
* XGBoost for the classification model
* Plotly & Matplotlib for visualizations

## 🚀 How to Run

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/GAN-Fraud-Detection-XGBoost.git](https://github.com/YOUR_USERNAME/GAN-Fraud-Detection-XGBoost.git)
    cd GAN-Fraud-Detection-XGBoost
    ```
2.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the Jupyter Notebook:**
    The complete code, from data loading to final evaluation, is contained in the `GAN_25_xgboost.ipynb` notebook.
    ```bash
    jupyter notebook GAN_25_xgboost.ipynb
    ```
