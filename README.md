# Deep Learning Projects

## AI Customer Support Intent Classifier

A PyTorch classifier that predicts the intent of an English customer support message. It learns from 26,872 Bitext examples across 27 intents, including order tracking, refunds, and account changes.

The model averages the embeddings of the message’s tokens, excluding padding, and predicts an intent with a feedforward network. The command-line tool returns the top predictions and flags messages for manual review when confidence is low, too many words are outside the vocabulary, or the input is too long.

### Run a prediction

From the repository root, install PyTorch and run the inference script with the included checkpoint.

```bash
python3 -m pip install torch
python3 "AI Customer Support Intent Classifier/intent_inference.py" "How can I track my order?" --top-k 3
```

The script prints a JSON result with the predicted intent, confidence scores, and routing status. It runs on CPU by default. Use `--device mps` on a Mac with PyTorch MPS support.

### Train and evaluate

Start Jupyter from the project folder so the notebook can find the dataset using its relative path.

```bash
cd "AI Customer Support Intent Classifier"
python3 -m pip install notebook torch numpy pandas matplotlib scikit-learn
python3 -m notebook 01_customer_intent_classifier.ipynb
```

The notebook covers text preprocessing, training, test-set evaluation, and checkpoint export. Its saved output reports 99.294% accuracy on the Bitext test split.

- [Training notebook](AI%20Customer%20Support%20Intent%20Classifier/01_customer_intent_classifier.ipynb)
- [Inference script](AI%20Customer%20Support%20Intent%20Classifier/intent_inference.py)
- [Trained checkpoint](AI%20Customer%20Support%20Intent%20Classifier/intent_classifier_v1.pth)
- [Dataset attribution and license](AI%20Customer%20Support%20Intent%20Classifier/DATASET-LICENSE.md)

