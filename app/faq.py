import os
import re
import pandas as pd
import chromadb
import torch
import ollama
from groq import Groq
from sentence_transformers.util import semantic_search
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- Configuration ---
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
chroma_client = chromadb.PersistentClient("./chroma_db")
embedding_function = SentenceTransformerEmbeddingFunction(model_name="paraphrase-multilingual-MiniLM-L12-v2")
collection_name = "faq_schemes_csv"

# --- Vision Analysis (Ollama) ---

def analyze_crop_disease(image_bytes, user_text, lang_code):
    # STEP 1: Fast Local Vision Analysis (Ollama)
    # We ask Ollama to just describe what it sees in English
    ollama_raw = ollama.chat(
        model='llama3.2-vision:11b-instruct-q4_K_M', 
        messages=[{'role': 'user', 'content': "Identify disease and treatment.", 'images': [image_bytes]}]
    )['message']['content']

    # STEP 2: Use Groq (Llama 3.3-70b) as the 'Translator & Reformatter'
    # This model is powerful enough to handle your transliterated 'user_text'
    labels = {
        'hi': "1. बिमारी का नाम\n2. दवाई/खाद\n3. अंदाजे कीमत\n4. मात्रा\n5. इस्तेमाल का तरीका",
        'mr': "1. रोगाचे नाव\n2. औषध/खत\n3. अंदाजे किंमत\n4. प्रमाण\n5. वापरण्याची पद्धत",
        'en': "1. Disease Name\n2. Product\n3. Price\n4. Quantity\n5. Method"
    }
    
    target_format = labels.get(lang_code, labels['en'])
    lang_name = "Marathi" if lang_code == 'mr' else "Hindi" if lang_code == 'hi' else "English"

    refiner_prompt = (
        f"You are a senior agronomist. The farmer's question is: '{user_text}'. "
        f"The technical analysis is: '{ollama_raw}'. "
        f"Translate and reformat this STRICTLY into {lang_name} using this EXACT 5-point format:\n\n"
        f"{target_format}\n\n"
        "RULES:\n"
        "- Respond ONLY in the requested language's script (Devanagari for Hindi/Marathi).\n"
        "- Do NOT add any 'Notes', 'Warnings', or extra text.\n"
        "- Use real Indian brands like IFFCO, Bayer, or Syngenta."
    )

    try:
        final_response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": refiner_prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.1
        )
        return final_response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

# --- RAG & FAQ Functions (Groq + ChromaDB) ---

def ingest_data_chromadb(file_path):
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw": "cosine"}
    )
    if collection.count() > 0:
        print(f"Collection {collection_name} already has data. Skipping ingestion.")
    else:
        try:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path, encoding='utf-8')
                documents = df['Question_EN'].to_list()
                ids = [f"id_{collection_name}_{i}" for i in range(len(df))]
                metadatas = df.drop(columns='Question_EN').to_dict(orient="records")

                collection.add(ids=ids, documents=documents, metadatas=metadatas)
                print(f"Ingested {len(documents)} documents into {collection_name}.")
                return True
            else:
                print(f"File not found: {file_path}")
                return False
        except Exception as e:
            print(f"Ingestion error: {e}")

def detect_language_with_llm(text):
    try:
        # We instruct the LLM to handle Romanized/Transliterated Indic text
        prompt = (
            f"Identify the underlying language of the following text, even if written in Roman/English script. "
            f"Respond with ONLY the code: 'hi' for Hindi/Hinglish, 'mr' for Marathi/Maranglish, or 'en' for English. "
            f"Text: \"{text}\""
        )
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.1, 
            max_tokens=5
        )
        response = chat_completion.choices[0].message.content.strip().lower() 
 
        # Use regex to find the code in case the LLM adds extra punctuation
        lang_match = re.search(r'\b(hi|mr|en)\b', response)
        return lang_match.group(0) if lang_match else 'en'
    except Exception:
        return 'en'

def translate_to_english_with_llm(text, source_lang):
    """
    Translates WhatsApp-style transliterated text into clean English.
    """
    if source_lang == 'en' and not any(c in text for c in ['a', 'e', 'i', 'o', 'u']): # Basic check
         return text
         
    try:
        prompt = (
            f"The following text is in {source_lang} (possibly written in Roman/English script). "
            f"Translate it into clear, standard English for a search query. "
            f"Respond with ONLY the translation. Text: '{text}'"
        )
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.2, 
            max_tokens=100
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception:
        return text

def generate_natural_answer(user_query, retrieved_context, language_code):
    language_map = {'en': 'English', 'hi': 'Hindi', 'mr': 'Marathi'}
    language_name = language_map.get(language_code, 'English')
    
    # We explicitly tell the AI to use the native script
    script_instruction = ""
    if language_code in ['hi', 'mr']:
        script_instruction = f" You MUST respond ONLY in the {language_name} language using the DEVANAGARI script."

    system_prompt = (
        f"You are 'Krishi Mitra', a helpful farming assistant.{script_instruction} "
        "Answer based ONLY on the provided info. Keep it simple and direct for a farmer. "
        "Do not include English words in your final answer if the language is Hindi or Marathi."
    )
    
    user_prompt = f"Question: '{user_query}'\n\nInformation: '{retrieved_context}'"
    
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.5, # Slightly higher for more natural phrasing
            max_tokens=500
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"(Error: {e}) " + retrieved_context

def semantic_router(english_query):
    """
    Decides the user's intent: CROP_RECOMMENDATION, MANDI_PRICE, or SCHEME_INFO.
    """
    prompt = f"""
    Analyze the following farming query: "{english_query}"
    Classify it into exactly ONE of these categories:
    - CROP_RECOMMENDATION: Asking what to grow, mentioning soil color/type, or location.
    - SCHEME_INFO: Asking about government schemes, subsidies, or general farming FAQ.
    - MANDI_PRICE: Inquiring about current market prices for crops by region(city/district/state).
    - GENERAL: Greetings like 'hello' or 'how are you'.
    
    Respond with ONLY the category name.
    """
    try:
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0, # Zero temperature for strict classification
            max_tokens=20
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return "SCHEME_INFO" # Default fallback
    
def get_crop_recommendation(user_text, lang_code):
    # This prompt tells Groq to act as an agricultural scientist
    system_prompt = (
        "You are an expert Indian Agronomist. The user will provide their location and soil color. "
        "Based on this, recommend 3 suitable crops. For each crop, provide: "
        "1. Why it suits that soil. 2. Best months to sow. 3. Expected yield. "
        f"Respond ONLY in Devanagari script for {lang_code}. No English filler."
    )
    
    try:
        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"
    
#    RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"

def get_mandi_prices(english_query, lang_code):

    import requests
    import json
    import urllib3
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    API_KEY = os.environ.get("DATA_GOV_API_KEY")
    RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"

    # -----------------------------------
    # 1. Flexible Extraction Prompt
    # -----------------------------------
    extraction_prompt = (
        "SYSTEM: You are a high-precision Agricultural Data Extractor. "
        f"USER_QUERY: {english_query} "

        "TASK: Extract these fields from the query:\n"
        "1. commodity\n"
        "2. district\n"
        "3. state\n"
        "4. market\n"
        "5. arrival_date\n\n"

        "RULES:\n"
        "1. Use common knowledge to infer state from district/city.\n"
        "2. If a field is not mentioned, return null.\n"
        "3. Output ONLY valid JSON.\n"
        "4. arrival_date should remain exactly as user mentioned.\n\n"

        "EXAMPLES:\n"

        "'Onion prices in Nashik' -> "
        "{\"commodity\":\"Onion\",\"district\":\"Nashik\",\"state\":\"Maharashtra\",\"market\":null,\"arrival_date\":null}\n\n"

        "'Soyabean price in Indore market on 12 May' -> "
        "{\"commodity\":\"Soyabean\",\"district\":\"Indore\",\"state\":\"Madhya Pradesh\",\"market\":\"Indore\",\"arrival_date\":\"12 May\"}"
    )

    try:

        # -----------------------------------
        # 2. Extract Fields
        # -----------------------------------
        extraction = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": extraction_prompt
                }
            ],
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"}
        )

        info = json.loads(extraction.choices[0].message.content)

        commodity = info.get('commodity')
        district = info.get('district')
        state = info.get('state')
        market = info.get('market')
        arrival_date = info.get('arrival_date')

        if commodity:
            commodity = commodity.title()

        if district:
            district = district.title()

        if state:
            state = state.title()

        if market:
            market = market.title()

        print("\n========== EXTRACTED DATA ==========")
        print(f"Commodity    : {commodity}")
        print(f"District     : {district}")
        print(f"State        : {state}")
        print(f"Market       : {market}")
        print(f"Arrival Date : {arrival_date}")

        # -----------------------------------
        # 3. Language-specific Errors
        # -----------------------------------
        lang_error = {
            'mr': "कृपया पिकाचे नाव सांगा (उदा. कांदा, गहू).",
            'hi': "कृपया फसल का नाम बताएं (जैसे प्याज, गेहूं)।",
            'en': "Please mention the crop name (e.g., Onion, Wheat)."
        }

        if not commodity:
            return lang_error.get(lang_code, lang_error['en'])

        # -----------------------------------
        # 4. Requests Session
        # -----------------------------------
        retry_strategy = Retry(
            total=1,
            backoff_factor=1
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)

        session = requests.Session()

        session.mount("https://", adapter)

        # -----------------------------------
        # 5. Build URL
        # -----------------------------------
        base_url = (
            f"https://api.data.gov.in/resource/{RESOURCE_ID}"
            f"?api-key={API_KEY}"
            f"&format=json"
            f"&limit=15"
f"&sort[Arrival_Date]=desc"
        )

        # API filters
        base_url += f"&filters[Commodity]={commodity}"

        if state:
            base_url += f"&filters[State]={state}"

        # District API filtering
        dist_url = base_url + (
            f"&filters[District]={district}"
            if district else ""
        )

        print("\n========== FINAL URL ==========")
        print(dist_url)

        # -----------------------------------
        # 6. API Request
        # -----------------------------------
        try:

            response = session.get(
                dist_url,
                timeout=120,
                verify=False,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "application/json",
                    "Connection": "keep-alive"
                }
            )

            print("\n========== STATUS CODE ==========")
            print(response.status_code)

            response.raise_for_status()

            records = response.json().get('records', [])

            # -----------------------------------
            # Local market filtering
            # -----------------------------------
            if market:

                filtered_records = [
                    r for r in records
                    if r.get("Market", "").strip().lower()
                    == market.strip().lower()
                ]

                if filtered_records:
                    records = filtered_records

            is_fallback = False

            # -----------------------------------
            # Fallback to state-level search
            # -----------------------------------
            if not records and district:

                print(f"\n⚠️ Falling back to state-wide search for {state}...")

                fallback_url = (
                    f"https://api.data.gov.in/resource/{RESOURCE_ID}"
                    f"?api-key={API_KEY}"
                    f"&format=json"
                    f"&limit=5"
                    f"&sort[Arrival_Date]=desc"
                    f"&filters[Commodity]={commodity}"
                )

                if state:
                    fallback_url += f"&filters[State]={state}"

                response = session.get(
                    fallback_url,
                    timeout=120,
                    verify=False,
                    headers={
                        "User-Agent": "Mozilla/5.0",
                        "Accept": "application/json",
                        "Connection": "keep-alive"
                    }
                )

                records = response.json().get('records', [])

                # -----------------------------------
                # Re-apply market filtering
                # -----------------------------------
                if market:

                    filtered_records = [
                        r for r in records
                        if r.get("Market", "").strip().lower()
                        == market.strip().lower()
                    ]

                    if filtered_records:
                        records = filtered_records

                is_fallback = True

        except Exception as api_error:

            print("\n❌ API ERROR")
            print(str(api_error))

            return (
                "सर्व्हर व्यस्त आहे."
                if lang_code == 'mr'
                else "सर्वर व्यस्त है।"
                if lang_code == 'hi'
                else "Server Busy."
            )
        # -----------------------------------
        # 7. No Data
        # -----------------------------------
        if not records:

            return (
                "माहिती उपलब्ध नाही."
                if lang_code == 'mr'
                else "जानकारी उपलब्ध नहीं है।"
                if lang_code == 'hi'
                else "No data available."
            )
        # -----------------------------------
        # 8. Exact Date Logic
        # -----------------------------------
        exact_date_found = False

        if arrival_date:

            filtered_records = [
                r for r in records
                if arrival_date.lower()
                in r.get("Arrival_Date", "").lower()
            ]

            if filtered_records:
                records = filtered_records
                exact_date_found = True

        # -----------------------------------
        # 8. Language Mapping
        # -----------------------------------
        lang_map = {
            'mr': 'Marathi (Devanagari)',
            'hi': 'Hindi (Devanagari)',
            'en': 'English'
        }

        target_lang = lang_map.get(lang_code, 'English')

        # -----------------------------------
        # 9. Raw Data
        # -----------------------------------
        from datetime import datetime

        # Sort latest records first if no date specified
        if not arrival_date:

            try:

                records = sorted(
                    records,
                    key=lambda x: datetime.strptime(
                        x.get("Arrival_Date", "01/01/1900"),
                        "%d/%m/%Y"
                    ),
                    reverse=True
                )

            except Exception as sort_error:
                print(f"Date sorting error: {sort_error}")


        raw_data = "\n".join([

            (
                f"Market: {r.get('Market', 'Unknown')}, "
                f"District: {r.get('District', 'Unknown')}, "
                f"Date: {r.get('Arrival_Date', 'Unknown')}, "
                f"Price: ₹{r.get('Modal_Price', 'Unknown')} per Quintal"
            )

            for r in records[:5]

        ])

        print("\n========== RAW DATA ==========")
        print(raw_data)

        # -----------------------------------
        # 12. Summary Prompt
        # -----------------------------------
        summary_prompt = (
            f"SYSTEM: You are Krishi Mitra, an intelligent agricultural assistant.\n\n"

            f"IMPORTANT RULES:\n"
            f"1. Respond ONLY in {target_lang}.\n"
            f"2. Keep response short, practical, and farmer-friendly.\n"
            f"3. Do NOT give long explanations.\n"
            f"4. Mention latest market price clearly.\n"
            f"5. Convert Quintal price into per Kg.\n"
            f"6. Mention market and district names.\n"
            f"7. Give simple sell/store advice.\n"
            f"8. By default, show latest available prices only.\n"
            f"10. NEVER mention years like 2007, 2014, historical data, or old data unless user explicitly asks.\n\n"

            f"DATA:\n{raw_data}\n\n"

            f"OUTPUT FORMAT:\n"
            f"- Latest price\n"
            f"- Price per Kg\n"
            f"- Short market trend\n"
            f"- Simple farmer advice\n"
        )


        # -----------------------------------
        # 11. Generate Final Summary
        # -----------------------------------
        final_summary = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": summary_prompt
                }
            ],
            model="llama-3.3-70b-versatile"
        )

        return final_summary.choices[0].message.content

    except Exception as e:

        print("\n❌ FINAL ERROR")
        print(str(e))

        return f"Error: {str(e)}"


def get_bot_response(query_text, lang_code):
    try:
        # 1. CLEAN: Convert transliterated/WhatsApp text to English for routing/search
        search_query = translate_to_english_with_llm(query_text, lang_code)
        
        # 2. ROUTE: Use Semantic Router to find intent
        intent = semantic_router(search_query)
        print(f"🚦 Route Detected: {intent}")

        # 3. EXECUTE: Logic based on intent
        
        # --- PATH A: Crop Recommendation ---
        if intent == "CROP_RECOMMENDATION":
            return get_crop_recommendation(query_text, lang_code)

        # --- PATH B: Mandi Prices ---
        elif intent == "MANDI_PRICE":
            return get_mandi_prices(search_query, lang_code)

        # --- PATH C: RAG / Scheme Info (Your existing logic) ---
        elif intent == "SCHEME_INFO":
            collection = chroma_client.get_collection(name=collection_name, embedding_function=embedding_function)
            results = collection.query(query_texts=[search_query], n_results=1)

            if not results['ids'] or not results['ids'][0]:
                return "माफ करा, मला माहिती सापडली नाही." if lang_code == 'mr' else "क्षमा करें, मुझे जानकारी नहीं मिली।"

            metadata = results['metadatas'][0][0]
            answer_col = f"Answer_{lang_code.upper()}"
            retrieved_answer = metadata.get(answer_col) or metadata.get('Answer_EN')
            
            return generate_natural_answer(query_text, retrieved_answer, lang_code)

        # --- PATH D: Greetings ---
        else:
            return "नमस्कार! मी कृषी मित्र आहे. मी तुम्हाला पीक सल्ला, बाजार भाव आणि योजनांबद्दल माहिती देऊ शकतो."

    except Exception as e:
        return f"Error: {str(e)}"