import pandas as pd
from sklearn.metrics import confusion_matrix

# Assuming X_train, X_test, y_train, y_test are already defined from previous code
# Assuming models dictionary is defined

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

# Save Confusion Matrix results to CSV
confusion_df = pd.DataFrame(confusion_results)
confusion_df.to_csv('confusion_matrices.csv', index=False)
print("\nConfusion Matrices exported to 'confusion_matrices.csv' ✅")
