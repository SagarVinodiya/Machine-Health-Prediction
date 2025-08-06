import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


df = pd.read_csv('predictive_maintenance.csv')

df = df.drop(columns=['UDI', 'Product ID', 'Failure Type'])
label_encoder = LabelEncoder()
df['Type'] = label_encoder.fit_transform(df['Type'])

X = df.drop(columns=['Target'])
y = df['Target']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
}


results = []

print("\n--- Model Performance Summary ---\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = report['1']['precision']
    recall = report['1']['recall']
    f1 = report['1']['f1-score']
    
    print(f"Model: {name}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision (Failure): {precision:.4f}")
    print(f"  Recall (Failure): {recall:.4f}")
    print(f"  F1-Score (Failure): {f1:.4f}")
    print("------------------------------")
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })


results_df = pd.DataFrame(results)
results_df.to_csv('model_performance_results.csv', index=False)
print("\nResults exported to 'model_performance_results.csv' ✅")


plt.figure(figsize=(10,6))
sns.barplot(x='Model', y='Accuracy', data=results_df)
plt.title('Model Accuracy Comparison')
plt.show()

plt.figure(figsize=(10,6))
results_melted = results_df.melt(id_vars=['Model'], value_vars=['Precision', 'Recall', 'F1-Score'], var_name='Metric', value_name='Score')
sns.barplot(x='Model', y='Score', hue='Metric', data=results_melted)
plt.title('Precision, Recall, F1-Score Comparison')
plt.show()



confusion_results = []

for name, model in models.items():
    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    confusion_results.append({
        'Model': name,
        'True Negative': tn,
        'False Positive': fp,
        'False Negative': fn,
        'True Positive': tp
    })

confusion_df = pd.DataFrame(confusion_results)
confusion_df.to_csv('confusion_matrices.csv', index=False)
print("\nConfusion Matrices exported to 'confusion_matrices.csv' ✅")
