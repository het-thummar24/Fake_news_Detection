# Model Artifacts

Saved artifacts are written to `models/saved/`:

- `text_pipeline.joblib` from `training/train_text_model.py`
- `trusted_reference_index.joblib` from `training/build_reference_index.py`
- `roberta_news/` from optional transformer fine-tuning
- `image_efficientnet.pt` from optional image training

Large trained weights are intentionally not committed. Train them from local copies of
Fakeddit, FakeNewsNet, LIAR, and Kaggle real/fake news datasets.
