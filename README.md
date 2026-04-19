# 🚢 Titanic Survival Prediction with Deep Learning

This project applies deep learning techniques to predict passenger survival on the Titanic dataset, one of the most well-known classification problems in data science.

---

## 📊 Project Overview

The goal of this project is to build a neural network model that predicts whether a passenger survived the Titanic disaster based on features such as age, gender, class, and family relationships.

We use a fully connected deep learning model (Dense Neural Network) to capture non-linear relationships in the data and improve prediction performance.

---

## 📁 Dataset

This project uses the official Kaggle Titanic competition dataset:

🔗 https://www.kaggle.com/competitions/titanic

The dataset includes:

- PassengerId
- Survived (Target Variable)
- Pclass
- Name
- Sex
- Age
- SibSp
- Parch
- Ticket
- Fare
- Cabin
- Embarked

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib / Seaborn

---

## ⚙️ Workflow

1. Data Loading
2. Data Cleaning
3. Handling Missing Values
4. Feature Engineering
5. Encoding Categorical Variables
6. Feature Scaling
7. Model Building (Deep Learning)
8. Model Training & Evaluation

---

## 🧠 Model Architecture

```python
model = Sequential()
model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

🔍 Model Details:
Activation: ReLU (hidden layers), Sigmoid (output)
Loss Function: Binary Crossentropy
Optimizer: Adam

🚀 Results
Validation Accuracy: ~84–85%
Balanced performance between training and validation sets
Demonstrates effective use of deep learning on tabular data
