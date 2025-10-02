from flask import Flask, request, render_template, Response
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import requests
from bs4 import BeautifulSoup
from gtts import gTTS
import cv2


# Initialize Flask app
app = Flask(__name__)

# Load model
model = load_model("frutis_model.h5")

# Class labels
labels = {
    0: 'apple', 1: 'banana', 2: 'beetroot', 3: 'bell pepper', 4: 'cabbage', 5: 'capsicum', 6: 'carrot',
    7: 'cauliflower', 8: 'chilli pepper', 9: 'corn', 10: 'cucumber', 11: 'eggplant', 12: 'garlic', 13: 'ginger',
    14: 'grapes', 15: 'jalepeno', 16: 'kiwi', 17: 'lemon', 18: 'lettuce', 19: 'mango', 20: 'onion', 21: 'orange',
    22: 'paprika', 23: 'pear', 24: 'peas', 25: 'pineapple', 26: 'pomegranate', 27: 'potato', 28: 'raddish',
    29: 'soy beans', 30: 'spinach', 31: 'sweetcorn', 32: 'sweetpotato', 33: 'tomato', 34: 'turnip', 35: 'watermelon'
}

# Fruits & Vegetables lists
fruits = ['Apple', 'Banana', 'Bell Pepper', 'Chilli Pepper', 'Grapes', 'Jalepeno', 'Kiwi', 'Lemon', 'Mango',
          'Orange', 'Paprika', 'Pear', 'Pineapple', 'Pomegranate', 'Watermelon']

vegetables = ['Beetroot', 'Cabbage', 'Capsicum', 'Carrot', 'Cauliflower', 'Corn', 'Cucumber', 'Eggplant', 'Ginger',
              'Lettuce', 'Onion', 'Peas', 'Potato', 'Raddish', 'Soy Beans', 'Spinach', 'Sweetcorn', 'Sweetpotato',
              'Tomato', 'Turnip']

# Calories Dictionary (fallback)
calorie_data = {
    "apple": "52 kcal", "banana": "96 kcal", "grapes": "69 kcal", "mango": "60 kcal",
    "orange": "47 kcal", "pear": "57 kcal", "pineapple": "50 kcal", "pomegranate": "83 kcal",
    "watermelon": "30 kcal", "kiwi": "61 kcal", "lemon": "29 kcal", "beetroot": "43 kcal",
    "bell pepper": "31 kcal", "cabbage": "25 kcal", "capsicum": "31 kcal", "carrot": "41 kcal",
    "cauliflower": "25 kcal", "chilli pepper": "40 kcal", "corn": "86 kcal", "cucumber": "16 kcal",
    "eggplant": "25 kcal", "garlic": "149 kcal", "ginger": "80 kcal", "jalepeno": "29 kcal",
    "lettuce": "15 kcal", "onion": "40 kcal", "peas": "81 kcal", "potato": "77 kcal",
    "raddish": "16 kcal", "soy beans": "446 kcal", "spinach": "23 kcal", "sweetcorn": "86 kcal",
    "sweetpotato": "86 kcal", "tomato": "18 kcal", "turnip": "28 kcal"
}


# ------------- Helper Functions -------------
def fetch_calories(prediction):
    try:
        url = f"https://www.google.com/search?q=calories+in+{prediction}"
        headers = {"User-Agent": "Mozilla/5.0"}
        req = requests.get(url, headers=headers, timeout=5).text
        scrap = BeautifulSoup(req, "html.parser")

        calories = scrap.find("div", class_="BNeawe iBp4i AP7Wnd")
        if not calories:
            calories = scrap.find("span", class_="BNeawe")

        if calories:
            return calories.text
        else:
            return calorie_data.get(prediction.lower(), "Not Found")

    except Exception as e:
        return calorie_data.get(prediction.lower(), "Not Found")


def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    confidence = np.max(prediction)
    class_index = np.argmax(prediction, axis=1)[0]

    if confidence < 0.7:
        return "Unknown", confidence
    else:
        return labels[class_index].capitalize(), confidence


# ------------- CAMERA FUNCTIONS -------------
camera = cv2.VideoCapture(0)


def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/camera')
def camera_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/capture')
def capture():
    success, frame = camera.read()
    if not success:
        return "⚠ Camera error!"

    filepath = os.path.join("static", "captured.jpg")
    cv2.imwrite(filepath, frame)

    result, confidence = prepare_image(filepath)

    if result == "Unknown":
        return render_template("confirm.html",
                               prediction=result,
                               confidence=round(confidence * 100, 2),
                               img_path=filepath)

    return render_template("result.html",
                           prediction=result,
                           category=("Vegetable" if result in vegetables else "Fruit"),
                           calories=fetch_calories(result),
                           img_path=filepath,
                           voice=None,
                           message="✅ Successfully recognized!")


# ------------- ROUTES -------------
@app.route('/')
def index():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded!"

    file = request.files['file']
    if file.filename == '':
        return "No file selected!"

    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    result, confidence = prepare_image(filepath)

    if result == "Unknown":
        return render_template("confirm.html",
                               prediction=result,
                               confidence=round(confidence * 100, 2),
                               img_path=filepath)

    return render_template("result.html",
                           prediction=result,
                           category=("Vegetable" if result in vegetables else "Fruit"),
                           calories=fetch_calories(result),
                           img_path=filepath,
                           voice=None,
                           message="✅ Successfully recognized!")


@app.route('/final', methods=['POST'])
def final_result():
    result = request.form['prediction']
    filepath = request.form['img_path']

    if result == "Unknown":
        return render_template("result.html",
                               prediction="Not a Fruit/Vegetable",
                               category="Not Recognized",
                               calories="Not Available",
                               img_path=filepath,
                               voice=None,
                               message="⚠ The system could not classify this image as a fruit or vegetable. Please try again with a clearer or different image.")

    category = "Vegetable" if result in vegetables else "Fruit"
    cal = fetch_calories(result)

    voice_file = None
    try:
        text = f"This is {result}. It belongs to {category} category. It has approximately {cal}."
        tts = gTTS(text=text, lang="en")
        voice_file = os.path.join("static", "voice.mp3")
        tts.save(voice_file)
    except Exception as e:
        print("Voice error:", e)

    return render_template("result.html",
                           prediction=result,
                           category=category,
                           calories=cal,
                           img_path=filepath,
                           voice=voice_file,
                           message="✅ Successfully recognized!")


# ------------- Main -------------
if __name__ == "__main__":
    if not os.path.exists("static"):
        os.makedirs("static")
    app.run(host="0.0.0.0", port=5000, debug=True)
