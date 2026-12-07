# Emotion in Urdu podcasts

Streamlit app for our Deep Learning course project. Upload one podcast episode as a CSV and the app tags every
clip with one of 12 emotions (neutral, sad, happy, anger, fear, disgust, surprise, contempt, sarcastic, excited,
sympathetic, hopeful).

## Input

A CSV with at least these columns:

| column       | meaning                                      |
|--------------|----------------------------------------------|
| `start_s`    | clip start time in seconds                   |
| `transcript` | Urdu text of the clip (`human_transcript` also accepted) |

If a column is missing the app says which one.

## Output

- Predictions table with a CSV download
- Share of each emotion per 5-minute bin
- Per-clip emotion timeline

## Model

[MuRIL](https://huggingface.co/google/muril-base-cased) (`google/muril-base-cased`, a pretrained BERT-base model
for 17 South-Asian languages including Urdu) mean-pooled embeddings → standardised → small MLP classifier with one
256-unit hidden layer (`models/classifier.pt`, `models/scaler.npz`, `models/config.json`). The MLP was trained
with focal loss and a class-balanced sampler on human emotion labels. MuRIL was chosen over Urdu-RoBERTa
(`urduhack/roberta-urdu-small`) by validation macro-F1. Test macro-F1 on 12 classes: 0.163. Runs on CPU; a ~150-clip episode took about
1 minute on a desktop CPU (Streamlit Community Cloud is slower).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
2. Pick this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings** set Python to **3.11**.

The first start downloads the ~950 MB MuRIL encoder from Hugging Face, so it takes a few minutes.
