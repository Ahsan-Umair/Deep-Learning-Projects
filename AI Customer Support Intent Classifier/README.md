# AI Customer Support Intent Classifier

This PyTorch project predicts the intent of an English customer support message. It covers 27 intents, including tracking an order, requesting a refund, and changing an account. The classifier can help route messages and flag cases that need human review.

## Run a prediction

From this project folder, install PyTorch and use the included checkpoint.

```bash
python3 -m pip install torch
python3 intent_inference.py "How can I track my order?" --top-k 3
```

The example returns `track_order` with about 96.2% confidence and a status of `accepted`. The JSON result also includes the other top predictions. The script flags a message for `manual_review` if confidence is low, too many words are outside the model’s vocabulary, or the message is truncated.

## Train and evaluate

Start Jupyter from this folder so the notebook can find the CSV.

```bash
python3 -m pip install notebook torch numpy pandas matplotlib scikit-learn
python3 -m notebook 01_customer_intent_classifier.ipynb
```

The notebook prepares the Bitext messages, builds a vocabulary, and trains a feedforward classifier on averaged token embeddings. Its saved output reports **99.294% accuracy** on the held-out Bitext test split.

## Project files

| File | Purpose |
| --- | --- |
| [Training notebook](01_customer_intent_classifier.ipynb) | Preprocesses the data, trains and evaluates the model, and exports the checkpoint. |
| [Inference script](intent_inference.py) | Loads the checkpoint and returns predictions for a new message. |
| [Model checkpoint](intent_classifier_v1.pth) | Stores the trained weights, vocabulary, intent labels, and inference settings. |
| [Bitext dataset](Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv) | Provides 26,872 customer support examples. See the [dataset license and attribution](DATASET-LICENSE.md). |
