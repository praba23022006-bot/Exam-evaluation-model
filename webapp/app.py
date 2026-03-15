import os
import sys
import torch

from flask import Flask, render_template, request, send_from_directory
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.evaluation import evaluate_with_ai

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "models/trocr-tamil-finetuned"

processor = TrOCRProcessor.from_pretrained(MODEL_PATH)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

@app.route("/", methods=["GET", "POST"])
def index():

    extracted_text = ""
    image_filename = None
    key_answer = ""
    rubrics = ""

    if request.method == "POST":

        key_answer = request.form.get("key_answer")
        rubrics = request.form.get("rubrics")

        if "image" in request.files:

            file = request.files["image"]

            if file.filename != "":

                image_filename = file.filename
                image_path = os.path.join(UPLOAD_FOLDER, image_filename)

                file.save(image_path)

                image = Image.open(image_path).convert("RGB")
                image = image.resize((384,384))

                pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

                generated_ids = model.generate(
                    pixel_values,
                    max_length=64,
                    num_beams=4,
                    early_stopping=True
                )

                extracted_text = processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True
                )[0]

    return render_template(
        "index.html",
        extracted_text=extracted_text,
        key_answer=key_answer,
        rubrics=rubrics,
        image_filename=image_filename
    )
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == "__main__":
    app.run(debug=True)