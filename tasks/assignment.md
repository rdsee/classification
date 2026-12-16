[14.12.2026 09:54] HwBot | ItGrind: 📖 README

Финансовые новости — анализ тональности для трейдеров

НЕОБХОДИМО ДЛЯ НАЧАЛА РАБОТЫ:

Вам понадобится датасет с финансовыми новостями и разметкой тональности.

Откуда взять данные:
1. Kaggle: "Financial Sentiment Analysis" или "Stock News Sentiment"
2. Hugging Face: dataset "financial_phrasebank"
3. Или создайте свой датасет из новостных сайтов

Формат данных (CSV файл):
Должны быть минимум две колонки:
• text — текст новости
• sentiment — тональность (positive/negative/neutral или цифры 0/1/2)

Пример:
text,sentiment
"Apple stocks rose 5% after earnings report",positive
"Company announces massive layoffs",negative
"Market remains stable despite volatility",neutral

---

ЧАСТЬ 1: EDA и разбор данных

1.1 Загрузка и первичный анализ

1. Создайте новую папку для проекта

2. Создайте Jupyter ноутбук или Python скрипт

3. Импортируйте библиотеки:
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

4. Загрузите ваш CSV файл:
df = pd.read_csv('ваш_файл.csv')

5. Если колонки называются иначе — переименуйте их:
df = df.rename(columns={'headline': 'text', 'label': 'sentiment'})

6. Выведите размерность: print(df.shape)

7. Выведите первые 5 строк: print(df.head())

8. Выведите информацию о типах данных: print(df.info())

9. Проверьте пропуски: print(df.isnull().sum())

10. Удалите строки с пропусками в тексте: df = df.dropna(subset=['text'])

11. Постройте график распределения классов:
sns.countplot(data=df, x='sentiment')
plt.title('Распределение классов')
plt.savefig('sentiment_distribution.png')

1.2 Анализ длин текстов

1. Создайте колонку с длиной текста:
df['text_length'] = df['text'].str.len()

2. Создайте колонку с количеством слов:
df['word_count'] = df['text'].str.split().str.len()

3. Постройте гистограмму длин:
df['text_length'].hist(bins=50)
plt.xlabel('Длина текста')
plt.ylabel('Количество')
plt.savefig('text_length_distribution.png')

4. Выведите примеры для каждого класса:
for sentiment in df['sentiment'].unique():
    print(f'\n=== Класс {sentiment} ===')
    print(df[df['sentiment'] == sentiment]['text'].iloc[0])

ЧАСТЬ 2: Подготовка данных

2.1 Очистка текста

1. Напишите функцию очистки:
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

2. Примените к данным:
df['text_clean'] = df['text'].apply(clean_text)

3. Удалите пустые тексты после очистки:
df = df[df['text_clean'].str.len() > 0]

2.2 Признаки

1. Добавьте колонки с признаками:
df['word_count_clean'] = df['text_clean'].str.split().str.len()
df['char_count'] = df['text_clean'].str.len()
df['dollar_count'] = df['text_clean'].str.count('$')

2. Преобразуйте метки классов в цифры, если они текстовые:
df['label'] = df['sentiment'].map({'negative': 0, 'neutral': 1, 'positive': 2})
# или используйте LabelEncoder из sklearn

ЧАСТЬ 3: Baseline модель

3.1 Подготовка признаков

1. Импортируйте нужное:
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

2. Создайте TF-IDF векторизатор:
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

3. Преобразуйте тексты:
X = vectorizer.fit_transform(df['text_clean'])
y = df['label'].values

4. Разделите на train/test:
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

3.2 Обучение baseline
[14.12.2026 09:54] HwBot | ItGrind: 1. Импортируйте и создайте модель:
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

model = LogisticRegression(max_iter=200, n_jobs=-1)

2. Обучите:
model.fit(X_train, y_train)

3. Сделайте предсказания:
y_pred = model.predict(X_test)

4. Выведите отчет:
print(classification_report(y_test, y_pred))

5. Посчитайте macro F1:
f1 = f1_score(y_test, y_pred, average='macro')
print(f'Macro F1: {f1:.4f}')

6. Сохраните baseline результат:
baseline_f1 = f1
with open('baseline_result.txt', 'w') as f:
    f.write(f'Baseline Macro F1: {f1:.4f}')

ЧАСТЬ 4: Улучшение модели

Цель: улучшить macro F1 минимум на 5%

4.1 Выберите подходы (минимум 3):

Подход 1 — Лемматизация:
import spacy
nlp = spacy.load('en_core_web_sm')

def lemmatize(text):
    doc = nlp(text)
    return ' '.join([token.lemma_ for token in doc])

df['text_lemm'] = df['text_clean'].apply(lemmatize)

Подход 2 — TF-IDF с триграммами:
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 3))

Подход 3 — Другая модель (Random Forest):
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, n_jobs=-1)

Подход 4 — Другая модель (LinearSVC):
from sklearn.svm import LinearSVC
model = LinearSVC(max_iter=2000)

Подход 5 — Подбор гиперпараметров:
from sklearn.model_selection import GridSearchCV

param_grid = {'C': [0.1, 1, 10]}
grid = GridSearchCV(LogisticRegression(max_iter=200), param_grid, cv=3)
grid.fit(X_train, y_train)
print(f'Лучший C: {grid.best_params_}')

4.2 Реализуйте и протестируйте

1. Для каждого подхода:
   - Подготовьте признаки (если нужно)
   - Обучите модель
   - Посчитайте macro F1
   - Сравните с baseline

2. Сохраняйте лучшие модели:
import joblib
joblib.dump(model, 'best_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

ЧАСТЬ 5: Сравнение и анализ

5.1 Таблица результатов

Создайте текстовый файл с таблицей:

| Метод | Macro F1 | Улучшение |
|-------|----------|-----------|
| Baseline TF-IDF + LogReg | 0.XX | - |
| [Ваш метод 1] | 0.XX | +X% |
| [Ваш метод 2] | 0.XX | +X% |

5.2 Confusion Matrix

1. Постройте матрицу ошибок:
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png')

5.3 Анализ ошибок

1. Найдите ошибки и сохраните оригинальные тексты до векторизации

2. Выведите несколько примеров ошибок

3. Сохраните анализ в файл error_analysis.txt

ЧАСТЬ 6: Предсказание на новых данных

6.1 Функция для предсказания

1. Напишите функцию:
def predict_sentiment(texts, model, vectorizer, clean_func=None):
    if isinstance(texts, str):
        texts = [texts]
    if clean_func:
        texts = [clean_func(t) for t in texts]
    X = vectorizer.transform(texts)
    predictions = model.predict(X)
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(X)
        return predictions, probs
    return predictions

2. Протестируйте на 3-5 новых примерах и выведите результаты

ЧТО СДАТЬ:
• Jupyter ноутбук или Python скрипты с кодом
• Графики EDA (распределение классов, длины текстов)
• Файл с таблицей сравнения методов
• Confusion Matrix график
• Файл с анализом ошибок
• Обученная лучшая модель

---
Удачи с реализацией! 🚀