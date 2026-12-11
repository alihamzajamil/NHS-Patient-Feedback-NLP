# NHS Patient Feedback NLP

A notebook-based MSc project that uses natural language processing to classify written patient feedback from Care Opinion. It asks two questions. Can a model identify whether a comment is positive, negative, or neutral? Can it assign several feedback categories to the same comment?

![Sentiment model comparison. Linear SVM and logistic regression reach 0.920 and 0.912 macro F1, ahead of pretrained RoBERTa and multinomial Naive Bayes.](docs/images/sentiment-models.png)

*Sentiment macro F1 on the notebooks’ 396-comment evaluation split. The Linear SVM had the highest recorded score.*

[Results](#results) · [Run the notebooks](#run-the-notebooks) · [Notebook guide](#notebook-guide) · [Data and licensing](#data-and-licensing)

## Data and approach

The [bundled CSV](datasets/raw/co_multi_label.csv) contains **1,998 feedback records**. Each row has a comment, a criticality score, and up to six category codes. The sentiment notebooks convert the sign of each usable score into a label. Negative scores map to negative, zero to neutral, and positive scores to positive. Of the **1,979** comments with a usable score, **83.83%** of comments were positive, **15.66%** were negative, and **0.51%** were neutral.

For sentiment, the preprocessing notebook uses a stratified 80/20 split and fits TF-IDF on the training data. Its features include single words and two-word phrases. The baseline notebook compares logistic regression, a linear support vector machine, and multinomial Naive Bayes. A separate notebook evaluates a pretrained CardiffNLP RoBERTa sentiment model on raw comments.

For category prediction, a comment can belong to several categories. The two category notebooks keep **29 of 51** observed codes using a minimum frequency of 30. They compare one-vs-rest logistic regression over TF-IDF features with a fine-tuned `bert-base-uncased` model. Each assigns labels by applying a probability threshold.

![Class distribution after cleaning. Positive feedback is 83.83%, negative is 15.66%, and neutral is 0.51%.](docs/images/sentiment-distribution.png)

## Results

### Sentiment classification

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Linear SVM | **0.937** | **0.920** |
| Logistic regression | 0.924 | 0.912 |
| Pretrained RoBERTa | 0.886 | 0.614 |
| Multinomial Naive Bayes | 0.859 | 0.384 |

Macro F1 gives each class equal weight. The difference between Naive Bayes’s accuracy and macro F1 shows how much aggregate accuracy can hide on this dataset. The neutral class represents a very small share of the data, so a handful of predictions can change its class-level score substantially.

### Multi-label category classification

| Model | Probability cutoff | Micro F1 | Macro F1 | Samples F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + one-vs-rest logistic regression | 0.20 | 0.445 | 0.191 | 0.415 |
| Fine-tuned BERT | 0.30 | 0.22 | 0.05 | 0.19 |

These are the saved notebook results, with BERT rounded to the precision of its classification report. The two runs use different cutoffs and their reports show different label support. BERT also uses its evaluation split during training. Treat the scores as exploratory results. They show the classical model ahead in the recorded runs and leave open how both would perform on a fresh common split with thresholds tuned on separate validation data.

For the full research write-up, see the [MSc project report](Ali%20Hamza_24042786%20MSc%20Project%202025-2026%20Report.pdf).

## Run the notebooks

The saved notebooks were run with Python 3.13.9. Set up an environment for the exploratory analysis and classical models first.

```sh
git clone https://github.com/alihamzajamil/NHS-Patient-Feedback-NLP.git
cd NHS-Patient-Feedback-NLP

python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas numpy matplotlib seaborn wordcloud nltk scikit-learn joblib
```

For the RoBERTa and BERT notebooks, install the transformer dependencies in the same environment. The first model runs download weights from Hugging Face. Fine-tuning BERT can take substantially longer than fitting the classical models on a CPU.

```sh
python -m pip install torch transformers accelerate
jupyter lab
```

You can also launch `jupyter lab` without the transformer dependencies to run notebooks 01–03 and 05. Use the kernel from the environment you created. The notebooks expect their working directory to be `notebooks/` so the relative data paths resolve. Preprocessing downloads the NLTK stopword list and WordNet, then writes a fresh TF-IDF vectorizer and processed split. Run it before the baseline notebook for the best compatibility with your installed scikit-learn version.

Some notebooks have in-notebook install cells. With the dependencies installed above, skip those cells, especially the first code cell in notebook 06, which explicitly exits the kernel after installing packages.

## Notebook guide

| Notebook | What to look for |
| --- | --- |
| [01 · Exploratory data analysis](notebooks/01_EDA.ipynb) | Missing values, class balance, text lengths, and word frequency |
| [02 · Preprocessing](notebooks/02%20%E2%80%94%20Preprocessing.ipynb) | Text normalization, stratified splitting, and training-only TF-IDF fitting |
| [03 · Sentiment baselines](notebooks/03_Model_Baseline.ipynb) | Per-class reports and comparison of the three classical models |
| [04 · Pretrained sentiment model](notebooks/04_Advanced_Model.ipynb) | CardiffNLP RoBERTa inference and sentiment evaluation |
| [05 · Multi-label baseline](notebooks/05_MultiLabel_Model.ipynb) | Category filtering, one-vs-rest logistic regression, and thresholded predictions |
| [06 · Multi-label BERT](notebooks/06_BERT_MultiLabel.ipynb) | Transformer fine-tuning, probability thresholds, and per-category evaluation |

## Data and licensing

The included data comes from the [Care Opinion API](https://www.careopinion.org.uk/info/api-v2) and is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [dataset notes](datasets/README.md) and the [Patient Experience Qualitative Data Categorisation framework](https://the-strategy-unit.github.io/PatientExperience-QDC/framework/framework3.html) for background on the source project. The [upstream pxtextmining project](https://github.com/The-Strategy-Unit/pxtextmining) documents the original patient-feedback classification work. The [MIT license](LICENSE) applies to the code. The README figures use aggregate counts and scores from the saved notebooks.
