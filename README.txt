# Customer Churn Prediction App

An end-to-end Machine Learning project to predict customer churn using the Telco Customer Churn dataset.  
The project includes data preprocessing, model training, EDA dashboard, and deployment using Streamlit.

---

## Features
- Exploratory Data Analysis (EDA)
- Feature Importance visualization
- ROC Curve analysis
- Recall-optimized churn prediction
- Interactive Streamlit UI
- Downloadable prediction report (CSV)

---

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Matplotlib, Seaborn

---

## Project Structure
Customer_Churn_App/
│── data/
│ └── churn.csv
│── model/
│ └── churn_model.pkl
│── app.py
│── train_model.py
│── requirements.txt


---

##  How to Run

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt

python train_model.py

streamlit run app.py