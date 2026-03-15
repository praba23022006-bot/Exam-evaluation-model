import os
from tkinter import font
from matplotlib import text
from matplotlib.pyplot import draw
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Trainer,
    TrainingArguments
)

DATASET_DIR = "dataset"
IMAGE_DIR = os.path.join(DATASET_DIR, "images")
LABEL_FILE = os.path.join(DATASET_DIR, "labels.csv")
MODEL_NAME = "microsoft/trocr-small-handwritten"
OUTPUT_DIR = "models/trocr-tamil-finetuned"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TamilDataset(Dataset):
    def __init__(self, image_dir, label_file, processor):
        self.image_dir = image_dir
        self.processor = processor
        self.data = pd.read_csv(label_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx]["filename"]
        text = self.data.iloc[idx]["text"]

        image = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze()

        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        ).input_ids.squeeze()

        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "labels": labels,
        }

processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.eos_token_id
model.config.vocab_size = model.config.decoder.vocab_size
model.to(device)

dataset = TamilDataset(IMAGE_DIR, LABEL_FILE, processor)
print("Dataset length:", len(dataset))

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    num_train_epochs=10,
    learning_rate=5e-5,
    logging_steps=1,
    save_total_limit=1,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

model.save_pretrained(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print("Training completed and model saved.")

import random

x = random.randint(10,40)
y = random.randint(30,60)

draw.text((x,y), text, fill="black", font=font)