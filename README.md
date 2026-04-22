# Fake News Detector

A complete Python NLP project that classifies a news-style text as likely real or fake using a lightweight Naive Bayes classifier and a built-in training dataset.

## Features

- Cleans and tokenizes input text
- Trains on a small labeled dataset
- Predicts `real` or `fake`
- Returns a confidence score
- Supports command-line execution
- Includes unit tests

## Project Structure

```text
Fake-News-Detector/
|-- data/
|   |-- dataset.json
|-- src/
|   |-- fake_news_detector/
|   |   |-- __init__.py
|   |   |-- classifier.py
|   |   |-- cli.py
|-- tests/
|   |-- test_fake_news_detector.py
|-- .gitignore
|-- LICENSE
|-- requirements.txt
|-- README.md
```

## How It Works

The classifier tokenizes each article, learns word frequencies for `real` and `fake` classes, and uses smoothed probabilities to classify new text.

## Run The Project

```bash
python -m src.fake_news_detector.cli
```

## Run Tests

```bash
python -m unittest discover -s tests
```

## Example Output

```text
Fake News Detector
==================
Prediction: fake
Confidence: 78.5%
```

## Future Improvements

- Expand the training dataset
- Save the trained model to disk
- Build a Flask or Streamlit interface
- Add CSV dataset import

## License

This project is licensed under the MIT License.
