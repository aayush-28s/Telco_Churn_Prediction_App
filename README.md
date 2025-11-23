# Telco Customer Churn Prediction

This project predicts whether a customer will leave the telecom service (churn).
The dataset contains information about customer plans, payments, internet services, and contracts.

## 1. Project Steps

### Step 1: Load the Dataset

* Imported the CSV file
* Removed spaces in column names
* Cleaned the TotalCharges column
* Dropped rows with missing values
* Converted the Churn column to 0 and 1

### Step 2: Feature Encoding

* Separated categorical and numerical columns
* Used OneHotEncoder with ColumnTransformer
* Combined encoded columns into a clean dataframe

### Step 3: Train-Test Split

Split the dataset into 80% training and 20% testing.

### Step 4: Models Used

I trained three machine-learning models:

| Model               | Accuracy | Notes                  |
| ------------------- | -------- | ---------------------- |
| Random Forest       | ~78%     | Good for baseline      |
| Logistic Regression | ~73%     | Fast but less accurate |
| XGBoost             | ~79%     | Best overall model     |

### Step 5: Best Model

**XGBoost performed the best** in terms of accuracy and balanced precision/recall.

### Step 6: Feature Importance

The most important features for churn prediction were:

* Contract type
* Monthly charges
* Tenure
* Payment method
* Internet service

### Step 7: Model Saving

I saved the XGBoost model using:

```python
import joblib
joblib.dump(model, "xgb_churn_model.pkl")
```

### Step 8: Streamlit UI (Optional)

A simple UI is added to run the model and test new inputs.

---

## 2. How to Run the Project

### Install required libraries:

```
pip install numpy pandas scikit-learn xgboost streamlit joblib
```

### Run the Streamlit app:

```
streamlit run app.py
```

---

## 3. Files in This Project

* `Telco_Customer_Churn.csv`
* `xgb_churn_model.pkl` (saved model)
* `app.py` (Streamlit UI)
* `README.md` (this file)

---

## 4. Conclusion

Machine learning can help telecom companies identify customers who may leave.
By understanding key features like contract, charges, and tenure, companies can take action early.
XGBoost provided the best performance in this project.

---

## 5. Author

Aayush Guptw – BSc.IT Student
