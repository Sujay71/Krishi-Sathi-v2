from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import chromadb
import torch
from groq import Groq
from sentence_transformers.util import semantic_search
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import re
import os
from gtts import gTTS
import io

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- Initialization ---

# Initialize the ChromaDB client
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Initialize the Groq client
# faq.py
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Declare the embedding function
embedding_function = SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2")

# --- Flask App Setup ---
app = Flask(__name__)
CORS(app)


# --- Core AI/DB Functions ---

def ingest_data(csv_file):
    collection_name = "farmer_schemes"
    try:
        collection = chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function,
            metadata={"hnsw": "cosine"}
        )
        if collection.count() > 0:
            print(f"✅ Collection contains {collection.count()} documents. Skipping ingestion.")
            return True

        df = pd.read_csv(csv_file, encoding='utf-8')
        documents = df["Question_EN"].tolist()
        metadatas = df.drop(columns=["Question_EN"]).to_dict('records')
        ids = [f"id_{i}" for i in range(len(df))]
        collection.add(documents=documents, metadatas=metadatas, ids=ids)
        print(f"✅ Successfully ingested {collection.count()} documents.")
        return True
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        return False


def detect_language_with_llm(text):
    if not groq_client: return 'en'
    try:
        prompt = f"Identify the language of the text. Respond with ONLY the two-letter ISO 639-1 code (hi, mr, or en). Text: '{text}'"
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.1, max_tokens=5
        )
        response = chat_completion.choices[0].message.content.strip().lower()
        lang_code = re.search(r'\b(hi|mr|en)\b', response)
        detected_lang = lang_code.group(0) if lang_code else 'en'
        print(f"✅ Language detected: {detected_lang}")
        return detected_lang
    except Exception:
        return 'en'


def translate_to_english_with_llm(text, source_lang):
    """
    Translates Hindi or Marathi text to English for better semantic search.
    """
    if source_lang == 'en' or not groq_client:
        return text

    print(f"- Translating '{text}' from {source_lang} to English for semantic search...")
    try:
        prompt = f"Translate the following text to English. Respond with ONLY the English translation.\n\nText: '{text}'"
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.2, max_tokens=100
        )
        translation = chat_completion.choices[0].message.content.strip()
        print(f"  - Translation result: '{translation}'")
        return translation
    except Exception as e:
        print(f"  - ❌ Translation failed: {e}. Using original text.")
        return text


def generate_natural_answer(user_query, retrieved_context, language_code):
    if not groq_client: return "(Groq client not configured) " + retrieved_context
    language_map = {'en': 'English', 'hi': 'Hindi', 'mr': 'Marathi'}
    language_name = language_map.get(language_code, 'English')
    system_prompt = (
        f"You are a helpful AI assistant for Indian farmers named 'Krishi Mitra'. "
        f"Answer the user's question based ONLY on the provided information, in clear and simple {language_name}. "
        "Do not add any information not in the context. Start your answer directly."
    )
    user_prompt = f"Question: '{user_query}'\n\nInformation: '{retrieved_context}'"
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.7, max_tokens=300
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"(LLM generation failed: {e}) " + retrieved_context


def get_bot_response(query_text, lang_code):
    try:
        # Step 1: Translate non-English queries to English for robust searching
        search_query = translate_to_english_with_llm(query_text, lang_code)

        # Step 2: Perform semantic search using the translated query
        collection = chroma_client.get_collection(name="farmer_schemes", embedding_function=embedding_function)
        collection_data = collection.get(include=["documents", "metadatas"])

        kb_embeddings = embedding_function(collection_data['documents'])
        query_embedding = embedding_function([search_query])  # Use translated query
        hits = semantic_search(torch.tensor(query_embedding), torch.tensor(kb_embeddings), top_k=1)

        print("\n--- Semantic Search Results ---")

        if not hits or not hits[0]:
            print("  - No matches found.")
            # Provide a helpful response in the original language
            if lang_code == 'mr': return "माफ करा, मला तुमच्या प्रश्नाचे उत्तर सापडले नाही."
            if lang_code == 'hi': return "क्षमा करें, मुझे आपके प्रश्न का उत्तर नहीं मिला।"
            return "Sorry, I could not find an answer to your question."

        hit = hits[0][0]
        score = hit['score']
        matched_index = hit['corpus_id']
        matched_question = collection_data['documents'][matched_index]
        print(f"  - Match Score: {score:.4f}")
        print(f"  - Matched KB Question: {matched_question}")

        metadata = collection_data['metadatas'][matched_index]
        answer_column = f"Answer_{lang_code.upper()}"
        retrieved_answer = metadata.get(answer_column)

        if pd.isna(retrieved_answer) or not retrieved_answer:
            print(f"  - No answer in {lang_code.upper()}, falling back to English.")
            retrieved_answer = metadata.get('Answer_EN')
            lang_code = 'en'

        print(f"  - Retrieving answer in: {lang_code.upper()}")
        # Step 3: Generate the final answer using the ORIGINAL query text for context
        return generate_natural_answer(query_text, retrieved_answer, lang_code)

    except Exception as e:
        print(f"❌ Error in get_bot_response: {e}")
        return f"An error occurred: {str(e)}"


# --- API Endpoints ---

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json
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


# --- Main Execution ---

if __name__ == '__main__':
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "schemes_kb.csv")
    if os.path.exists(csv_path):
        ingest_data(csv_path)
    else:
        print(f"⚠️  Warning: CSV file not found at '{csv_path}'.")

    app.run(debug=True, port=5000)

