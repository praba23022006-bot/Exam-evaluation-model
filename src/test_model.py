from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

model_path = "models/trocr-tamil-finetuned"

processor = TrOCRProcessor.from_pretrained(model_path)
model = VisionEncoderDecoderModel.from_pretrained(model_path)

image = Image.open("dataset/images/sample_1.png").convert("RGB")

pixel_values = processor(images=image, return_tensors="pt").pixel_values

generated_ids = model.generate(pixel_values)

text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("Predicted:", text)