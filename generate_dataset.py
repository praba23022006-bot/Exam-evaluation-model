import os
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

os.makedirs("dataset/images", exist_ok=True)

sentences = [
"தமிழ் ஒரு செம்மொழி",
"கல்வி மனிதனை உயர்த்தும்",
"நாம் தினமும் கற்றுக்கொள்ள வேண்டும்",
"தமிழ் மொழி அழகானது",
"அறிவு வாழ்க்கையை மாற்றும்",
"இந்த திட்டம் மிகவும் பயனுள்ளதாக உள்ளது",
"முயற்சி வெற்றிக்கு வழி காட்டும்",
"படிப்பு வாழ்க்கையை மேம்படுத்தும்",
"தமிழ் பண்பாடு பெருமைமிகு",
"ஒன்றுபட்டால் வெற்றி உறுதி",
]

data = []

for i, text in enumerate(sentences):
    img = Image.new("RGB", (600,120), "white")
    draw = ImageDraw.Draw(img)

    draw.text((20,40), text, fill="black")

    filename = f"line{i+1}.png"
    img.save(f"dataset/images/{filename}")

    data.append([filename, text])

df = pd.DataFrame(data, columns=["filename","text"])
df.to_csv("dataset/labels.csv", index=False)

print("Dataset created successfully!")