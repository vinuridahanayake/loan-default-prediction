import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

cols_needed = [
    'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
    'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
    'purpose', 'dti', 'delinq_2yrs', 'fico_range_low', 'fico_range_high',
    'inq_last_6mths', 'open_acc', 'pub_rec', 'revol_bal', 'revol_util',
    'total_acc', 'loan_status'
]
df = pd.read_csv(r'C:\Users\ASUS\Desktop\Loan risk analysis model\loan data.csv' ,  usecols=cols_needed, low_memory=False)
print(df.shape)
print(df['loan_status'].value_counts())

# Keep only clear-outcome loans
df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]

# Create binary target: 1 = defaulted, 0 = paid back
df['default'] = (df['loan_status'] == 'Charged Off').astype(int)

print(df.shape)
# shows the % split
print(df['default'].value_counts(normalize=True))  

print(df.dtypes)  #tells which columns are numbers vs text.
print(df.isnull().sum())  #how many missing values each column has

# --- Handle missing values ---
df['emp_length'] = df['emp_length'].fillna('Unknown')
df = df.dropna(subset=['dti', 'inq_last_6mths', 'revol_util'])

# --- Clean 'term' (e.g. " 36 months" -> 36) ---
df['term'] = df['term'].str.extract('(\d+)').astype(int)

# --- Clean 'emp_length' (e.g. "10+ years" -> 10, "< 1 year" -> 0) ---
def clean_emp_length(val):
    if val == 'Unknown':
        return -1  # separate flag for unknown, so it's not confused with 0 years
    if '<' in val:
        return 0
    return int(val.split()[0].replace('+', ''))

df['emp_length'] = df['emp_length'].apply(clean_emp_length)

print(df.shape)
print(df.dtypes)
print(df.isnull().sum().sum())  # should be 0 now

# Drop loan_status (already captured by 'default') and grade (redundant with sub_grade)
df = df.drop(columns=['loan_status', 'grade'])

# One-hot encode remaining categorical columns
categorical_cols = ['sub_grade', 'home_ownership', 'verification_status', 'purpose']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print(df.shape)
print(df.columns.tolist())

#################################################

# Separate features (X) and target (y) again, fresh
X = df.drop(columns=['default'])
y = df['default']

# Split first, then scale — IMPORTANT: fit the scaler only on training data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn scale from train data + apply it
X_test_scaled = scaler.transform(X_test)         # apply the SAME scale to test data (don't refit!)

# Retrain Logistic Regression on scaled data
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

###############################################

from sklearn.ensemble import RandomForestClassifier

# Random Forest doesn't need scaled data (trees split on raw thresholds, scale doesn't matter)
# so we can use the original X_train / X_test, not the scaled versions

rf_model = RandomForestClassifier(
    n_estimators=100,       # number of trees in the forest
    max_depth=10,           # limits how deep each tree can grow (prevents overfitting)
    class_weight='balanced',
    random_state=42,
    n_jobs=-1               # uses all CPU cores to speed up training
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

#increasing  max_depth/n_estimators

rf_model_tuned = RandomForestClassifier(
    n_estimators=300,       # more trees: 100 -> 300
    max_depth=20,           # deeper trees: 10 -> 20
    min_samples_leaf=5,     # prevents overly specific leaf nodes (helps control overfitting since depth increased)
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_model_tuned.fit(X_train, y_train)

y_pred_rf_tuned = rf_model_tuned.predict(X_test)
print(confusion_matrix(y_test, y_pred_rf_tuned))
print(classification_report(y_test, y_pred_rf_tuned))

#XG Boost Implementation
from xgboost import XGBClassifier

# XGBoost handles class imbalance via scale_pos_weight instead of class_weight
# scale_pos_weight = (number of negative class) / (number of positive class)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,               # XGBoost trees are usually kept shallower than Random Forest's
    learning_rate=0.1,         # how much each tree corrects the previous one's errors
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss'
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))


