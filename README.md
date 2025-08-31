# Credit Card Fraud Detection using GANs and XGBoost

This project demonstrates an effective approach to tackling extreme class imbalance in financial transaction data by using a **Generative Adversarial Network (GAN)** to synthesize new data for the minority class (fraudulent transactions). The newly augmented dataset is then used to train a high-performance **XGBoost** classifier.

![credit card fraud detection](https://www.thesslstore.com/blog/wp-content/uploads/2022/09/credit-card-fraud-detection-methods-banner.jpg)

## 🎯 Project Overview

Standard classifiers trained on imbalanced data tend to ignore the minority class, leading to poor fraud detection. This project implements a full end-to-end pipeline to address this challenge:
1.  **Data Preprocessing:** Normalizing the 'Time' and 'Amount' features.
2.  **Generative AI:** Building and training a GAN to learn the underlying distribution of the fraudulent transactions and generate realistic, synthetic fraud samples.
3.  **Data Augmentation:** Combining the original training data with the GAN-generated data to create a balanced dataset.
4.  **Model Training:** Training an XGBoost classifier on both the original (imbalanced) and the new (GAN-augmented) datasets.
5.  **Evaluation:** Rigorously comparing the model's performance to demonstrate the effectiveness of the GAN-based approach.

## 📊 Dataset Description

The project utilizes the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

* **Content:** The dataset contains credit card transactions from European cardholders that occurred over two days in September 2013.
* **Features:** It contains 30 numerical features. Due to confidentiality, features `V1` through `V28` are principal components from a PCA transformation. The only original features are `Time` (seconds elapsed since the first transaction) and `Amount` (transaction value).
* **Target:** The `Class` column is the response variable, taking a value of 1 in case of fraud and 0 otherwise.
* **Key Challenge:** The dataset is highly imbalanced. Fraudulent transactions account for only **492 out of 284,807 transactions (0.172%)**.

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
