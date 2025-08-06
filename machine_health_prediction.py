import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Load Data
df = pd.read_csv('predictive_maintenance.csv')
df = df.drop(columns=['UDI', 'Product ID', 'Failure Type'])
df['Type'] = LabelEncoder().fit_transform(df['Type'])

# Split Features and Target
X = df.drop(columns=['Target'])
y = df['Target']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate Accuracy
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Predict New Machine Data (Fixed to prevent warnings)
new_data = pd.DataFrame([[300, 310, 1500, 40, 10, 2]], columns=X.columns)
new_data_scaled = scaler.transform(new_data)
prediction = model.predict(new_data_scaled)

if prediction[0] == 0:
    print("Prediction: Machine is Healthy ✅")
else:
    print("Prediction: Machine is Likely to Fail ❌")
