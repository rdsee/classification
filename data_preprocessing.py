import re

import pandas as pd
import spacy

nlp = spacy.load('en_core_web_sm')


def clean_text(text):
    """Приводит текст к нижнему регистру, убирает HTML-теги и лишние пробелы."""
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)   # HTML-теги -> пробел
    text = re.sub(r'\s+', ' ', text)       # много пробелов -> один
    text = text.strip()                    # пробелы по краям
    return text


def lemmatize(text):
    """Приводит слова к начальной форме: rises, rising -> rise."""
    doc = nlp(text)
    return ' '.join([token.lemma_ for token in doc])


def prepare_data(path):
    """Загружает CSV и возвращает очищенный df с числовой меткой label."""
    df = pd.read_csv(path)
    df = df.rename(columns={'Sentence': 'text', 'Sentiment': 'sentiment'})
    df = df.dropna(subset=['text'])

    # 1. Очистка текста + удаление пустых строк
    df['text_clean'] = df['text'].apply(clean_text)
    df = df[df['text_clean'].str.len() > 0]

    # 2. Метки -> числа
    df['label'] = df['sentiment'].map({'negative': 0, 'neutral': 1, 'positive': 2})

    # 3. Дубли: все конфликты в датасете - пара negative/neutral.
    #    Сортируем так, чтобы negative (0) шёл первым, и оставляем первую копию,
    #    иначе потеряем больше половины и так маленького класса negative.
    df = df.sort_values('label', kind='stable')
    df = df.drop_duplicates(subset=['text_clean'], keep='first')
    df = df.sort_index().reset_index(drop=True)

    # 4. Простые признаки
    df['word_count_clean'] = df['text_clean'].str.split().str.len()
    df['char_count'] = df['text_clean'].str.len()
    df['dollar_count'] = df['text_clean'].str.count(r'\$')  # \$ - сам знак доллара

    return df
