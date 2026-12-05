
import re
import unicodedata
import argparse
import json

from pathlib import Path

import torch
import torch.nn as nn


class IntentClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes,
        pad_id,
        dropout_rate
    ):

        super().__init__()

        self.pad_id = pad_id

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id
        )

        self.fc1 = nn.Linear(
            embedding_dim,
            hidden_dim
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(
            p=dropout_rate
        )

        self.fc2 = nn.Linear(
            hidden_dim,
            num_classes
        )


    def forward(self, x):

        embedded = self.embedding(x)

        mask = (
            x != self.pad_id
        ).unsqueeze(-1)

        mask = mask.to(embedded.dtype)

        masked_embeddings = embedded * mask

        summed_embeddings = masked_embeddings.sum(
            dim=1
        )

        token_counts = mask.sum(
            dim=1
        ).clamp(min=1)

        pooled = summed_embeddings / token_counts

        hidden = self.fc1(pooled)

        activated = self.relu(hidden)

        dropped = self.dropout(activated)

        logits = self.fc2(dropped)

        return logits


def normalize_placeholder(match):

    placeholder = match.group(1)

    placeholder = re.sub(
        r"\W+",
        "_",
        placeholder
    ).strip("_")

    return " " + placeholder + " "


def normalize_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    text = text.replace("’", "'").replace("‘", "'")

    text = re.sub(
        r"\{\{\s*(.*?)\s*\}\}",
        normalize_placeholder,
        text
    )

    text = re.sub(
        r"[^\w\s']",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


class IntentPredictor:

    def __init__(
        self,
        checkpoint_path,
        device="cpu"
    ):

        self.device = torch.device(device)

        if (
            self.device.type == "mps"
            and not torch.backends.mps.is_available()
        ):

            raise RuntimeError("MPS is not available.")

        self.checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if self.checkpoint["format_version"] != 1:

            raise ValueError(
                "Unsupported checkpoint format."
            )

        self.config = self.checkpoint[
            "model_config"
        ]

        self.word_to_idx = self.checkpoint[
            "word_to_idx"
        ]

        self.id_to_label = self.checkpoint[
            "id_to_label"
        ]

        preprocessing = self.checkpoint[
            "preprocessing_config"
        ]

        inference = self.checkpoint[
            "inference_config"
        ]

        self.max_len = preprocessing["max_len"]

        self.pad_id = preprocessing["pad_id"]

        self.unk_id = preprocessing["unk_id"]

        self.confidence_threshold = inference[
            "confidence_threshold"
        ]

        self.max_oov_rate = inference[
            "max_oov_rate"
        ]

        self.num_classes = self.config[
            "num_classes"
        ]

        self.model = IntentClassifier(
            **self.config
        )

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"],
            strict=True
        )

        self.model.to(self.device)

        self.model.eval()


    def prepare_input(self, message):

        if not isinstance(message, str):

            raise TypeError(
                "Message must be a string."
            )

        clean_message = normalize_text(message)

        tokens = clean_message.split()

        if not tokens:

            raise ValueError(
                "Message contains no valid tokens."
            )

        retained_tokens = tokens[:self.max_len]

        encoded = [

            self.word_to_idx.get(
                token,
                self.unk_id
            )

            for token in retained_tokens
        ]

        unknown_count = sum(

            token not in self.word_to_idx

            for token in retained_tokens
        )

        oov_rate = (
            unknown_count / len(retained_tokens)
        )

        padding_needed = (
            self.max_len - len(encoded)
        )

        padded = (
            encoded
            + [self.pad_id] * padding_needed
        )

        input_tensor = torch.tensor(
            padded,
            dtype=torch.long
        ).unsqueeze(0)

        return {

            "clean_message": clean_message,

            "input_tensor": input_tensor,

            "oov_rate": oov_rate,

            "truncated": len(tokens) > self.max_len
        }


    def predict(self, message, top_k=3):

        if not isinstance(top_k, int):

            raise TypeError(
                "top_k must be an integer."
            )

        if not 1 <= top_k <= self.num_classes:

            raise ValueError(
                "Invalid top_k value."
            )

        try:

            prepared = self.prepare_input(message)

        except (TypeError, ValueError) as error:

            return {

                "message": message,

                "status": "invalid_input",

                "reason": str(error),

                "predicted_intent": None
            }

        input_tensor = prepared[
            "input_tensor"
        ].to(self.device)

        self.model.eval()

        with torch.no_grad():

            logits = self.model(input_tensor)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            top_probs, top_indices = torch.topk(
                probabilities,
                k=top_k,
                dim=1
            )

        top_probs = (
            top_probs.squeeze(0).cpu().tolist()
        )

        top_indices = (
            top_indices.squeeze(0).cpu().tolist()
        )

        predictions = []

        for class_id, probability in zip(
            top_indices,
            top_probs
        ):

            predictions.append({

                "intent": self.id_to_label[class_id],

                "class_id": class_id,

                "confidence": probability
            })

        confidence = predictions[0]["confidence"]

        review_reasons = []

        if confidence < self.confidence_threshold:

            review_reasons.append(
                "Low prediction confidence"
            )

        if prepared["oov_rate"] > self.max_oov_rate:

            review_reasons.append(
                "Too many unknown words"
            )

        if prepared["truncated"]:

            review_reasons.append(
                "Input exceeded maximum sequence length"
            )

        if review_reasons:

            status = "manual_review"

            reason = "; ".join(review_reasons)

        else:

            status = "accepted"

            reason = "Passed preliminary routing checks"

        return {

            "message": message,

            "clean_message": prepared["clean_message"],

            "predicted_intent": predictions[0]["intent"],

            "confidence": confidence,

            "top_predictions": predictions,

            "oov_rate": prepared["oov_rate"],

            "truncated": prepared["truncated"],

            "status": status,

            "reason": reason
        }


if __name__ == "__main__":

    default_checkpoint = Path(
        __file__
    ).with_name(
        "intent_classifier_v1.pth"
    )

    parser = argparse.ArgumentParser(

        description="Customer Support Intent Classifier"
    )

    parser.add_argument(
        "message",
        type=str,
        help="Customer message to classify"
    )

    parser.add_argument(
        "--checkpoint",
        default=str(default_checkpoint)
    )

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "mps"]
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    predictor = IntentPredictor(
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    result = predictor.predict(
        args.message,
        top_k=args.top_k
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )
