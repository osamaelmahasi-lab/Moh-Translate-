from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
import torch
from transformers import NllbTokenizer, NllbForConditionalGeneration
import cv2
import numpy as np
import pytesseract
from PIL import Image
import requests
from io import BytesIO
import os

app = Flask(__name__)

# تحميل نموذج NLLB-200
tokenizer = NllbTokenizer.from_pretrained('facebook/nllb-200')
model = NllbForConditionalGeneration.from_pretrained('facebook/nllb-200')

# قائمة اللغات المدعومة
languages = {
    'af': 'Afrikaans',
    'am': 'Amharic',
    'ar': 'Arabic',
    'as': 'Assamese',
    'ay': 'Aymara',
    'az': 'Azerbaijani',
    'be': 'Belarusian',
    'bn': 'Bengali',
    'bho': 'Bhojpuri',
    'bs': 'Bosnian',
    'bg': 'Bulgarian',
    'ca': 'Catalan',
    'ceb': 'Cebuano',
    'zh': 'Chinese (Simplified)',
    'zh-TW': 'Chinese (Traditional)',
    'co': 'Corsican',
    'hr': 'Croatian',
    'cs': 'Czech',
    'da': 'Danish',
    'nl': 'Dutch',
    'en': 'English',
    'eo': 'Esperanto',
    'et': 'Estonian',
    'fi': 'Finnish',
    'fr': 'French',
    'fy': 'Frisian',
    'gl': 'Galician',
    'ka': 'Georgian',
    'de': 'German',
    'el': 'Greek',
    'gu': 'Gujarati',
    'ht': 'Haitian Creole',
    'ha': 'Hausa',
    'haw': 'Hawaiian',
    'he': 'Hebrew',
    'hi': 'Hindi',
    'hmn': 'Hmong',
    'hu': 'Hungarian',
    'is': 'Icelandic',
    'ig': 'Igbo',
    'ilo': 'Ilocano',
    'id': 'Indonesian',
    'ga': 'Irish',
    'it': 'Italian',
    'ja': 'Japanese',
    'jv': 'Javanese',
    'kn': 'Kannada',
    'kk': 'Kazakh',
    'km': 'Khmer',
    'rw': 'Kigali',
    'ko': 'Korean',
    'ku': 'Kurdish',
    'ky': 'Kyrgyz',
    'lo': 'Lao',
    'la': 'Latin',
    'lv': 'Latvian',
    'lt': 'Lithuanian',
    'lb': 'Luxembourgish',
    'mk': 'Macedonian',
    'mg': 'Malagasy',
    'ms': 'Malay',
    'ml': 'Malayalam',
    'mt': 'Maltese',
    'mi': 'Maori',
    'mr': 'Marathi',
    'mn': 'Mongolian',
    'my': 'Myanmar',
    'ne': 'Nepali',
    'no': 'Norwegian',
    'or': 'Odia',
    'ps': 'Pashto',
    'fa': 'Persian',
    'pl': 'Polish',
    'pt': 'Portuguese',
    'pa': 'Punjabi',
    'ro': 'Romanian',
    'ru': 'Russian',
    'sm': 'Samoan',
    'gd': 'Scots Gaelic',
    'sr': 'Serbian',
    'st': 'Sesotho',
    'sn': 'Shona',
    'sd': 'Sindhi',
    'si': 'Sinhala',
    'sk': 'Slovak',
    'sl': 'Slovenian',
    'so': 'Somali',
    'es': 'Spanish',
    'su': 'Sundanese',
    'sw': 'Swahili',
    'sv': 'Swedish',
    'tl': 'Tagalog',
    'tg': 'Tajik',
    'ta': 'Tamil',
    'tt': 'Tatar',
    'te': 'Telugu',
    'th': 'Thai',
    'tr': 'Turkish',
    'tk': 'Turkmen',
    'uk': 'Ukrainian',
    'ur': 'Urdu',
    'ug': 'Uyghur',
    'uz': 'Uzbek',
    'vi': 'Vietnamian',
    'cy': 'Welsh',
    'xh': 'Xhosa',
    'yi': 'Yiddish',
    'yo': 'Yoruba',
    'zu': 'Zulu'
}

# مسار حفظ الملفات
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# دليل تحميل الملفات
@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        if file:
            filename = secure_filename(file.filename)
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
            return jsonify({'filename': filename}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ترجمة النص
@app.route('/translate_text', methods=['POST'])
def translate_text():
    try:
        text = request.form['text']
        target_language = request.form['language']
        if not text or not target_language:
            return jsonify({'error': 'Text and language are required'}), 400
        if target_language not in languages:
            return jsonify({'error': 'Invalid language'}), 400
        inputs = tokenizer(text, return_tensors='pt')
        translated_tokens = model.generate(**inputs, forced_bpe_prefix=target_language)
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        return jsonify({'translated_text': translated_text}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ترجمة الصورة
@app.route('/translate_image', methods=['POST'])
def translate_image():
    try:
        image_file = request.files['image']
        target_language = request.form['language']
        if not image_file or not target_language:
            return jsonify({'error': 'Image and language are required'}), 400
        if target_language not in languages:
            return jsonify({'error': 'Invalid language'}), 400
        image = Image.open(image_file)
        text = pytesseract.image_to_string(image)
        inputs = tokenizer(text, return_tensors='pt')
        translated_tokens = model.generate(**inputs, forced_bpe_prefix=target_language)
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        return jsonify({'translated_text': translated_text}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ترجمة الفيديو
@app.route('/translate_video', methods=['POST'])
def translate_video():
    try:
        video_file = request.files['video']
        target_language = request.form['language']
        if not video_file or not target_language:
            return jsonify({'error': 'Video and language are required'}), 400
        if target_language not in languages:
            return jsonify({'error': 'Invalid language'}), 400
        video = cv2.VideoCapture(video_file)
        translated_video = []
        while video.isOpened():
            ret, frame = video.read()
            if not ret:
                break
            text = pytesseract.image_to_string(frame)
            inputs = tokenizer(text, return_tensors='pt')
            translated_tokens = model.generate(**inputs, forced_bpe_prefix=target_language)
            translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
            cv2.putText(frame, translated_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            translated_video.append(frame)
        return jsonify({'translated_video': translated_video}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ترجمة الرابط
@app.route('/translate_url', methods=['POST'])
def translate_url():
    try:
        url = request.form['url']
        target_language = request.form['language']
        if not url or not target_language:
            return jsonify({'error': 'URL and language are required'}), 400
        if target_language not in languages:
            return jsonify({'error': 'Invalid language'}), 400
        response = requests.get(url)
        if response.status_code != 200:
            return jsonify({'error': 'Invalid URL'}), 400
        if url.endswith('.jpg') or url.endswith('.png'):
            image = Image.open(BytesIO(response.content))
            text = pytesseract.image_to_string(image)
            inputs = tokenizer(text, return_tensors='pt')
            translated_tokens = model.generate(**inputs, forced_bpe_prefix=target_language)
            translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
            return jsonify({'translated_text': translated_text}),
200
        elif url.endswith('.mp4') or url.endswith('.avi'):
            video = cv2.VideoCapture(url)
            translated_video = []
            while video.isOpened():
                ret, frame = video.read()
                if not ret:
                    break
                text = pytesseract.image_to_string(frame)
                inputs = tokenizer(text, return_tensors='pt')
                translated_tokens = model.generate(**inputs, forced_bpe_prefix=target_language)
                translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
                cv2.putText(frame, translated_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                translated_video.append(frame)
            return jsonify({'translated_video': translated_video}), 200
        return jsonify({'error': 'Invalid URL'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# روابط التطبيق
@app.route('/')
def index():
    return 'Welcome to Moh Translate'

@app.route('/languages', methods=['GET'])
def get_languages():
    return jsonify(languages)

if __name__ == '__main__':
    app.run(debug=True)
