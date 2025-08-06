import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load Data
df = pd.read_csv('predictive_maintenance.csv')  # CSV must be in same folder

# Preprocess
df = df.drop(columns=['UDI', 'Product ID', 'Failure Type'])
label_encoder = LabelEncoder()
df['Type'] = label_encoder.fit_transform(df['Type'])

X = df.drop(columns=['Target'])
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Predict New Data Example
new_data = [[300, 310, 1500, 40, 10, 2]]  # Example machine data
new_data_scaled = scaler.transform(new_data)
prediction = model.predict(new_data_scaled)

if prediction[0] == 0:
    print("Prediction: Machine is Healthy ✅")
else:
    print("Prediction: Machine is Likely to Fail ❌")
