import joblib

from data_preprocessing import clean_text
from experiments import lemmatize

model = joblib.load('best_model/best_model.pkl')
vectorizer = joblib.load('best_model/vectorizer.pkl')


def predict_sentiment(text, model=model, vectorizer=vectorizer):
    """Определяет тональность одной финансовой новости.

    Вход:  text - строка на английском, чистить заранее не нужно.
    Выход: (label, confidence)
           label      - 'negative', 'neutral' или 'positive'
           confidence - уверенность модели от 0 до 1

    Пример: predict_sentiment('Company profit fell sharply') -> ('negative', 0.92)
    """
    # Та же подготовка, что и при обучении
    text = clean_text(text)
    text_lemm = lemmatize(text)
    text_vec = vectorizer.transform([text_lemm])

    predict = model.predict(text_vec)[0]
    names = {0: 'negative', 1: 'neutral', 2: 'positive'}
    label = names[predict]

    probs = model.predict_proba(text_vec)[0]
    return label, probs.max()


if __name__ == '__main__':
    examples = [
        'Company profit fell sharply',
        'Net sales rose 12% to a record high',
        'The company is headquartered in Helsinki',
        'Profit did not fall',
        input('Enter to predict: '),
    ]
    for text in examples:
        label, confidence = predict_sentiment(text)
        print(f'{label:<10} {confidence:.2f}   {text}')
