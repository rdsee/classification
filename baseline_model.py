from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    f1_score,
)

from data_preprocessing import prepare_data

DATA_PATH = 'data/data.csv'
data = prepare_data(DATA_PATH)
model = LogisticRegression(max_iter=500)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

X = data['text_clean']
y = data['label'].values

def modelling(model: object, vectorizer: object, X: object = X) -> tuple[Any, Any]:
    trainX, testX, trainY, testY = train_test_split(X, y, random_state=42, test_size=0.2, stratify=y)

    trainX_vec = vectorizer.fit_transform(trainX)
    testX_vec = vectorizer.transform(testX)

    model.fit(trainX_vec, trainY)
    y_pred = model.predict(testX_vec)

    return testY, y_pred

if __name__ == '__main__':
    testY, y_pred = modelling(model, vectorizer)
    print(classification_report(testY, y_pred))

    f1 = f1_score(testY, y_pred, average='macro')
    print(f'Macro F1: {f1:.4f}')

    baseline_f1 = f1
    with open('reports/baseline_result.txt', 'w') as f:
        f.write(f'Baseline Macro F1: {f1:.4f}')









