import os

import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

REPORTS_DIR = 'reports'
os.makedirs(REPORTS_DIR, exist_ok=True)


def section(title):
    """Печатает заголовок раздела, чтобы вывод было легко читать."""
    print('\n' + '=' * 60)
    print(title)
    print('=' * 60)


# 1. Загрузка
df = pd.read_csv('data/data.csv')
df = df.rename(columns={'Sentence': 'text', 'Sentiment': 'sentiment'})

section('1. Размер и первые строки')
print('shape:', df.shape)
print(df.head())

# 2. Типы, пропуски, дубликаты
section('2. Типы колонок и пропуски')
df.info()
print('\nПропуски по колонкам:')
print(df.isnull().sum())
df = df.dropna(subset=['text'])

section('3. Дубликаты')
dup_texts = df.duplicated(subset=['text']).sum()
print('Повторяющихся текстов:', dup_texts)

# Тексты, которые встречаются больше одного раза с РАЗНЫМИ метками
labels_per_text = df.groupby('text')['sentiment'].nunique()
conflicts = (labels_per_text > 1).sum()
print('Из них с конфликтующими метками:', conflicts)


# 4. Распределение классов
section('4. Распределение классов')
print(df['sentiment'].value_counts())
print('\nДоли:')
print(df['sentiment'].value_counts(normalize=True).round(3))

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='sentiment')
plt.title('Распределение классов')
plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/sentiment_distribution.png')
plt.close()  # закрываем фигуру, чтобы следующий график не лёг поверх

# 5. Длины текстов
df['text_length'] = df['text'].str.len()
df['word_count'] = df['text'].str.split().str.len()

section('5. Длина текстов (символы)')
print(df['text_length'].describe().round(1))

section('6. Количество слов по классам')
print(df.groupby('sentiment')['word_count'].describe().round(1))

plt.figure(figsize=(10, 5))
df['text_length'].hist(bins=50)
plt.title('Распределение длины текстов')
plt.xlabel('Длина текста (символы)')
plt.ylabel('Количество строк')
plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/text_length_distribution.png')
plt.close()

# 7. Примеры текстов
section('7. Примеры текстов по классам')
for sentiment in df['sentiment'].unique():
    print(f'\n--- {sentiment} ---')
    examples = df[df['sentiment'] == sentiment]['text'].head(3)
    for text in examples:
        print('*', text)

