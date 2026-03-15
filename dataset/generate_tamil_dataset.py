import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import random

os.makedirs("dataset/images", exist_ok=True)

sentences = [
"தமிழ் ஒரு செம்மொழி",
"கல்வி மனிதனை உயர்த்தும்",
"நாம் தினமும் கற்றுக்கொள்ள வேண்டும்",
"தமிழ் மொழி அழகானது",
"அறிவு வாழ்க்கையை மாற்றும்",
"முயற்சி வெற்றிக்கு வழி காட்டும்",
"படிப்பு வாழ்க்கையை மேம்படுத்தும்",
"தமிழ் பண்பாடு பெருமைமிகு",
"ஒன்றுபட்டால் வெற்றி உறுதி",
"தமிழ் உலகின் பழமையான மொழி"
]

font = ImageFont.truetype("dataset/NotoSansTamil-Regular.ttf", 42)

data = []

for i in range(200):

    text = random.choice(sentences)

    img = Image.new("RGB",(700,120),"white")
    draw = ImageDraw.Draw(img)

    draw.text((20,40), text, fill="black", font=font)

    filename = f"sample_{i}.png"

    img.save(f"dataset/images/{filename}")

    data.append([filename,text])

df = pd.DataFrame(data,columns=["filename","text"])
df.to_csv("dataset/labels.csv",index=False)

print("Dataset created successfully")