# Sentiment Analysis of Emoji-Fused Reviews: Paper Implementation with MLflow

**Paper implemented:** A. Khan, D. Majumdar & B. Mondal, *"Sentiment analysis of emoji fused reviews using machine learning and Bert"*,
Scientific Reports 15, 7538 (2025). https://doi.org/10.1038/s41598-025-92286-0 (PDF in [`paper/`](paper/))

The paper classifies US-airline tweets (positive / negative / neutral) and compares three ways of handling emojis and emoticons:

| Variant | Emojis / emoticons | Class imbalance |
|---|---|---|
| I | removed | not handled |
| II | replaced by tag words (in-built emoji dictionary) | SMOTE |
| III | replaced by sentiment words (custom dictionary EMOJIXT) | SMOTE |

The models are SVM, Logistic Regression, Random Forest and Multinomial Naive Bayes on TF-IDF / Word2Vec features, plus a fine-tuned BERT-base.

## Repository contents

| Path | What it is |
|---|---|
| `Emoji_Sentiment_Analysis_MLflow.ipynb` | the complete implementation with outputs: data, emoji handling, preprocessing, ML models, BERT, MLflow tracking, Model Registry, comparison with the paper and observations |
| `paper/` | the research paper |
| `data/Tweets.csv` | Twitter US Airline Sentiment dataset (14,640 tweets); the notebook downloads it automatically if missing |
| `results/` | CSV / PNG exports written by the notebook (results of all runs, comparison with the paper, observations) |
| `screenshots/mlflow_runs.png` | screenshot of the MLflow UI (77 runs, metrics, parameters, registered model) |
| `requirements.txt` | packages for running outside Colab |

## Results at a glance

Test accuracy, paper vs. this implementation (ML models with TF-IDF features). The paper balances the data **before** the train-test split;
the *leak-free* columns apply the same augmentation to the training split only.

| Model | Paper: Variants I / II / III | Ours, paper protocol | Ours, leak-free |
|---|---|---|---|
| SVM  | 0.72 / 0.74 / 0.74 | 0.783 / 0.878 / 0.879 | 0.783 / 0.771 / 0.768 |
| LR   | 0.73 / 0.75 / 0.75 | 0.780 / 0.840 / 0.838 | 0.780 / 0.774 / 0.775 |
| RF   | 0.73 / 0.85 / 0.85 | 0.768 / 0.886 / 0.881 | 0.768 / 0.759 / 0.756 |
| MNB  | 0.67 / 0.81 / 0.80 | 0.705 / 0.820 / 0.820 | 0.705 / 0.761 / 0.761 |
| BERT | 0.85 / 0.91 / 0.92 | 0.816 / 0.950 / 0.954 | 0.816 / 0.838 / 0.823 |

* With the paper's protocol we reproduce, and even exceed, the reported results.
* With the leak-free protocol the improvement of Variants II/III disappears.
* The emoji strategy alone changes accuracy by less than 1 point; only 5.8 % of the tweets contain emojis.

The full discussion is in the notebook.

![MLflow UI](screenshots/mlflow_runs.png)

## How to run on Google Colab (recommended)

1. Open https://colab.research.google.com, then **File → Upload notebook** and choose `Emoji_Sentiment_Analysis_MLflow.ipynb`
   (or, once this repository is on GitHub, **File → Open notebook → GitHub** and paste the repository URL).
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. **Runtime → Run all.** The first cell installs `mlflow`, `gensim`, `imbalanced-learn` and `emoji`; everything else is pre-installed on Colab.
   If Colab shows *"restart session"* after the install, click it and then **Run all** again.
4. Wait for the run to finish. The executed run took about **2 hours** on a T4: 24 min for the 72 classical-ML runs, then about 1.5 h
   for the 5 BERT runs × 10 epochs. Keep the browser tab open so the session doesn't disconnect.
5. **Section 11** starts the MLflow server and opens the UI through a temporary Cloudflare tunnel (Colab's own port links did not
   work in Firefox). Open the experiment *Emoji-Fused-Airline-Sentiment* or the *Model registry* page and take the screenshot.
6. **Section 12** downloads `mlflow_store.zip` (MLflow database + artifacts + result CSVs) and copies everything to Google Drive.

Faster run options are in the "Run options" cell of Section 1: `BERT_EPOCHS` (paper: 10), `BERT_PAPER_PROTOCOL` (2 extra BERT runs), `RUN_BERT`, `RUN_ML`.

## Running locally instead (optional)

Use **Python 3.10 to 3.13** (gensim has no Windows wheels for 3.14). A GPU is strongly recommended for BERT.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu    # or the CUDA build
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Emoji_Sentiment_Analysis_MLflow.ipynb --ExecutePreprocessor.timeout=-1
mlflow ui --backend-store-uri sqlite:///mlflow.db                   # http://127.0.0.1:5000
```

## Implementation notes

* **Emoji dictionaries.** Variant II uses the Unicode CLDR names from the `emoji` package (`emoji.demojize`), an in-built emoji dictionary.
  The authors' EMOJIXT dictionary is copyrighted and unpublished, so Variant III uses **EMOJIXT-lite** (330 emojis + 32 emoticon forms
  mapped to sentiment words), built the same way and covering every emoji in the dataset.
* **SMOTE protocol.** The paper balances the data **before** splitting. The notebook runs every SMOTE configuration twice:
  the *paper protocol* (SMOTE before the split) and a *leak-free protocol* (SMOTE on the training split only, tested on real tweets).
  This lets the comparison separate the effect of emojis from the effect of data leakage.
* **BERT.** `bert-base-uncased`, max length 80, batch 16, 10 epochs, lr 3e-5, Adam, 80:10:10 split, as in the paper. SMOTE cannot
  generate text, so Variants II/III use random over-sampling of minority-class tweets.

## Experiment tracking (MLflow)

* Experiment **`Emoji-Fused-Airline-Sentiment`**, SQLite backend (`mlflow.db`) so the Model Registry is available.
* **77 runs:** 72 classical-ML runs (3 emoji strategies × 3 balancing protocols × 2 feature types × 4 classifiers) and 5 BERT runs.
* Each run logs **parameters** (variant, emoji strategy, protocol, features, hyper-parameters, split sizes), **metrics** (accuracy, macro/weighted F1,
  per-class precision/recall/F1, training time; per-epoch training/validation curves for BERT), the **dataset**, a **confusion matrix**, a
  **classification report** and the **trained model** (a pipeline that accepts raw tweets).
* **Model Registry:** the best leak-free models are registered with the alias `champion`:
  * `airline-sentiment-ml`: Variant III, LR, TF-IDF; accuracy 0.775, macro-F1 0.708.
  * `airline-sentiment-bert`: Variant I BERT; accuracy 0.816, macro-F1 0.757.

  Both are then loaded via `models:/<name>@champion` and evaluated as in a separate testing environment.

## Submitting

Push this folder to a GitHub repository. Large files (`mlartifacts/`, `models/`, `mlflow_store.zip`) are excluded by `.gitignore`.
Submit the repository link and the MLflow screenshot on MS Teams.
