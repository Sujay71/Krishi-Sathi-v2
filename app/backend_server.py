from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import re
import os
from gtts import gTTS
import io
from faq import ingest_data_chromadb, detect_language_with_llm, translate_to_english_with_llm, generate_natural_answer, get_bot_response
from faq import analyze_crop_disease # Import the new function
import base64
app = Flask(__name__)
CORS(app)

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json #[{'MESSAGE':'',
                            # 'LANGUAGE':HINDI }]
        user_message = data.get('message', '')
        if not user_message:
            return jsonify({'error': 'No message provided', 'success': False}), 400

        detected_language = detect_language_with_llm(user_message)
        response_text = get_bot_response(user_message, detected_language)

        return jsonify({
            'response': response_text,
            'language': detected_language,
            'success': True
        })
    except Exception as e:
        print(f"❌ API Error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/api/tts', methods=['POST'])
def text_to_speech():
    try:
        data = request.json
        text = data.get('text', '')
        lang = data.get('lang', 'en')

        if not text: return jsonify({'error': 'No text provided'}), 400

        print(f"🔊 Generating audio for '{text[:30]}...' in language '{lang}'")

        mp3_fp = io.BytesIO()
        tts = gTTS(text=text, lang=lang)
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)

        return send_file(mp3_fp, mimetype='audio/mpeg', as_attachment=False)
    except Exception as e:
        print(f"❌ TTS Error: {e}")
        return jsonify({'error': str(e)}), 500
    

@app.route('/api/vision', methods=['POST'])
def vision_analysis():
    try:
        data = request.json
        image_base64 = data.get('image')
        user_text = data.get('message', 'Identify this disease')
        lang = data.get('lang', 'auto')

        # NEW: If lang is 'auto', detect it from the user's text
        if lang == 'auto':
            lang = detect_language_with_llm(user_text)
            print(f"🔍 Auto-detected language for Vision: {lang}")

        if "," in image_base64:
            image_base64 = image_base64.split(",")[1]

        image_bytes = base64.b64decode(image_base64)
        
        # Now 'lang' is correctly identified as 'mr' or 'hi'
        result_text = analyze_crop_disease(image_bytes, user_text, lang)

        return jsonify({'response': result_text, 'language': lang, 'success': True})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500
if __name__ == '__main__':
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "schemes_kb.csv")
    if os.path.exists(csv_path):
        ingest_data_chromadb(csv_path)
    else:
        print(f"⚠️  Warning: CSV file not found at '{csv_path}'.")

    app.run(debug=False, port=5000)
