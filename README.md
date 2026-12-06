# Sentiment Analysis of Emoji-Fused Reviews

| Variant | Emojis / emoticons | Class imbalance |
|---|---|---|
| I | removed | not handled |
| II | replaced by tag words (in-built emoji dictionary) | SMOTE |
| III | replaced by sentiment words (custom dictionary EMOJIXT) | SMOTE |

The models are SVM, Logistic Regression, Random Forest and Multinomial Naive Bayes on TF-IDF / Word2Vec features, plus a fine-tuned BERT-base.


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



![MLflow UI](screenshots/mlflow_runs.png)

![MLflow run comparison](screenshots/mlflow_compare_runs.png)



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


