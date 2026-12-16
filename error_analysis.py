import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

from baseline_model import data
from data_preprocessing import lemmatize


model = joblib.load('best_model/best_model.pkl')
vectorizer = joblib.load('best_model/vectorizer.pkl')

train, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data["label"])
test_lemm = test["text_clean"].apply(lemmatize)
testX_vec = vectorizer.transform(test_lemm)
y_pred = model.predict(testX_vec)

test["pred"] = y_pred
errors = test[test["pred"] != test["label"]]
print(len(errors))
print(errors[["text_clean", "label", "pred"]].head(10))

if __name__ == '__main__':
    f1 = f1_score(test["label"], y_pred, average='macro')
    print(f"f1: {f1:.4f}")

    cm = confusion_matrix(test["label"], y_pred)
    plt.figure(figsize=(8, 6))
    names = ['negative', 'neutral', 'positive']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=names, yticklabels=names)
    plt.title('Confusion Matrix')
    plt.ylabel('True (правильный ответ)')
    plt.xlabel('Predicted (ответ модели)')
    plt.savefig('reports/confusion_matrix.png')