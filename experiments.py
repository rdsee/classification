import spacy
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC

from baseline_model import data, modelling
import joblib
import os

nlp = spacy.load('en_core_web_sm')


def lemmatize(text):
    """Приводит слова к начальной форме: rises, rising -> rise."""
    doc = nlp(text)
    return ' '.join([token.lemma_ for token in doc])


def run_experiment(name, model, ngram_range, texts):
    """Обучает модель и печатает macro F1 и recall класса negative."""
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=ngram_range)
    testY, y_pred = modelling(model, vectorizer, texts)

    f1 = f1_score(testY, y_pred, average='macro')
    recall_negative = recall_score(testY, y_pred, average=None)[0]
    print(f'{name:<40} F1: {f1:.4f}   recall negative: {recall_negative:.2f}')


if __name__ == '__main__':
    clean = data['text_clean']
    lemm = data['text_clean'].apply(lemmatize)

    print('--- Меняем одну вещь относительно baseline ---')
    run_experiment('Baseline', LogisticRegression(max_iter=500), (1, 2), clean)
    run_experiment('Триграммы', LogisticRegression(max_iter=500), (1, 3), clean)
    run_experiment('Лемматизация', LogisticRegression(max_iter=500), (1, 2), lemm)
    run_experiment('Balanced', LogisticRegression(max_iter=500, class_weight='balanced'), (1, 2), clean)
    run_experiment('LinearSVC', LinearSVC(), (1, 2), clean)

    print('\n--- Комбинации: лемматизация + триграммы ---')
    run_experiment('LogReg balanced', LogisticRegression(max_iter=500, class_weight='balanced'), (1, 3), lemm)
    run_experiment('LinearSVC', LinearSVC(), (1, 3), lemm)
    run_experiment('LinearSVC balanced', LinearSVC(class_weight='balanced'), (1, 3), lemm)
    run_experiment('RandomForest', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), (1, 3), lemm)

    # GridSearchCV сам перебирает значения C и оставляет лучшее
    grid = GridSearchCV(
        LogisticRegression(max_iter=500, class_weight='balanced'),
        {'C': [0.1, 1, 10]},
        cv=3,
        scoring='f1_macro',
    )
    run_experiment('LogReg balanced + GridSearch', grid, (1, 3), lemm)
    print('Лучший C:', grid.best_params_)

    best_vectorizer = TfidfVectorizer(max_features=5000, ngram_range = (1, 3))
    best_model = LogisticRegression(max_iter=500, class_weight='balanced')

    testY, y_pred = modelling(best_model, best_vectorizer, lemm)
    print('Лучшая модель:', round(f1_score(testY, y_pred, average='macro'), 4))

    os.makedirs('best_model', exist_ok=True)
    joblib.dump(best_model, 'best_model/best_model.pkl')
    joblib.dump(best_vectorizer, 'best_model/vectorizer.pkl')