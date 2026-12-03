# 🌾 Krishi Sathi — AI Farmer Assistant

**Krishi Sathi** (UI name: *Krishi Mitra*) is a multilingual, voice-enabled AI assistant for Indian farmers. Farmers can ask questions in **Hindi, Marathi or English** — typed, spoken, or even in WhatsApp-style transliterated text (e.g. *"mujhe pm kisan ke baare me batao"*) — and get answers in their own language and script, read aloud if they want.

It covers four everyday needs:

| Need | What Krishi Sathi does |
|---|---|
| 📜 **Government schemes** | Answers questions about PM-KISAN, PMFBY, KCC, PKVY, PMKSY, Soil Health Card and e-NAM using a curated knowledge base (RAG). |
| 💰 **Mandi prices** | Fetches live commodity prices from the Government of India's open data API (data.gov.in) for a crop and region. |
| 🌱 **Crop recommendation** | Suggests 3 suitable crops from the farmer's location and soil colour/type, with sowing months and expected yield. |
| 📷 **Crop disease detection** | Diagnoses a disease from a photo of the crop and recommends treatment, product, quantity and approximate price. |

---

## ✨ Features

- **Multilingual & transliteration-aware** — language is auto-detected; Romanised Hindi/Marathi is understood and replies come in Devanagari.
- **Semantic intent routing** — an LLM classifies every query as `SCHEME_INFO`, `MANDI_PRICE`, `CROP_RECOMMENDATION` or `GENERAL` and sends it to the right pipeline.
- **Retrieval-Augmented Generation** — scheme answers are retrieved from a ChromaDB vector store (multilingual sentence embeddings) and rewritten naturally by the LLM, so answers stay grounded in verified content.
- **Vision-based diagnosis** — a local vision model (Llama 3.2 Vision via Ollama) analyses the image; Llama 3.3 70B (Groq) reformats the result into a fixed 5-point answer in the farmer's language.
- **Voice in, voice out** — speech input through the browser's Web Speech API (`hi-IN`) and spoken replies through Google Text-to-Speech.
- **Lightweight frontend** — a single `index.html` chat UI (React 18 + Tailwind via CDN), no build step needed.

---

## 🏗️ Architecture

```
            ┌──────────────────────────────┐
            │  index.html (React chat UI)  │  text · voice · image
            └──────────────┬───────────────┘
                           │ HTTP (localhost:5000)
            ┌──────────────▼───────────────┐
            │   Flask API (backend_server) │
            │  /api/chat  /api/vision  /api/tts
            └──────┬───────────┬───────────┘
                   │           │
     ┌─────────────▼──┐   ┌────▼──────────────────┐
     │ Language detect│   │ Ollama: llama3.2-vision│ ──► Groq reformat (hi/mr/en)
     │ + translate    │   └───────────────────────┘
     │ (Groq LLM)     │
     └───────┬────────┘
             │
     ┌───────▼────────┐
     │ Semantic router│
     └─┬────┬────┬────┘
       │    │    │
       │    │    └─► CROP_RECOMMENDATION ─► Groq agronomist prompt
       │    └──────► MANDI_PRICE ─────────► data.gov.in API ─► Groq summary
       └───────────► SCHEME_INFO ─────────► ChromaDB (RAG) ─► Groq answer
```

---

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask, Flask-CORS |
| LLM | Groq API — `llama-3.3-70b-versatile` |
| Vision | Ollama — `llama3.2-vision:11b-instruct-q4_K_M` (runs locally) |
| Vector DB | ChromaDB (persistent) |
| Embeddings | Sentence-Transformers — `paraphrase-multilingual-MiniLM-L12-v2` |
| Data | pandas, data.gov.in Mandi price API |
| Speech | gTTS (text-to-speech), Web Speech API (speech-to-text) |
| Frontend | React 18, Tailwind CSS, Babel standalone (CDN) |

---

## 📁 Project structure

```
Krishi-Sathi/
├── app/
│   ├── backend_server.py     # Main Flask server: /api/chat, /api/vision, /api/tts
│   ├── faq.py                # Core logic: routing, RAG, mandi prices, crop advice, vision
│   ├── backend.py            # Earlier standalone version (schemes chat + TTS only)
│   ├── index.html            # Chat UI
│   ├── resources/
│   │   └── schemes_kb.csv    # Scheme knowledge base (EN / HI / MR answers)
│   ├── chroma_db/            # Persisted vector store
│   └── .env.example          # Template for API keys
├── requirements.txt
└── README.md
```

---

## 🚀 Getting started

### Prerequisites

- Python **3.10+** (developed on 3.11)
- A free **Groq API key** — <https://console.groq.com/keys>
- A **data.gov.in API key** — <https://data.gov.in> (register → *My Account* → API key)
- **Ollama** installed (only needed for photo diagnosis) — <https://ollama.com>

### 1. Clone and install

```bash
git clone https://github.com/Sujay71/Krishi-Sathi-v2.git
cd Krishi-Sathi-v2

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install ollama            # Python client for the vision feature
```

### 2. Configure API keys

Copy the template and add your keys:

```bash
cp app/.env.example app/.env
```

```env
GROQ_API_KEY=your-groq-api-key
DATA_GOV_API_KEY=your-data-gov-in-api-key
```

`app/.env` is git-ignored — never commit real keys.

### 3. Pull the vision model (optional)

```bash
ollama pull llama3.2-vision:11b-instruct-q4_K_M
```

### 4. Point the server at the knowledge base

In `app/backend_server.py`, set `csv_path` to the CSV inside this repo:

```python
csv_path = os.path.join(os.path.dirname(__file__), "resources", "schemes_kb.csv")
```

### 5. Run

```bash
cd app
python backend_server.py
```

The API starts on **http://127.0.0.1:5000**. On first run the scheme CSV is embedded into ChromaDB (later runs skip this step).

Then open `app/index.html` in your browser (or serve it with `python -m http.server 8000` and visit <http://localhost:8000>).

---

## 🔌 API reference

### `POST /api/chat`
Text question → answer in the detected language.

```json
// request
{ "message": "PM kisan yojana kya hai?" }

// response
{ "response": "प्रधानमंत्री किसान सम्मान निधि ...", "language": "hi", "success": true }
```

### `POST /api/vision`
Crop photo (base64) + optional question → 5-point diagnosis.

```json
// request
{ "image": "data:image/jpeg;base64,...", "message": "ya panala kay jhala?", "lang": "auto" }

// response
{ "response": "1. रोगाचे नाव: ...\n2. औषध/खत: ...", "language": "mr", "success": true }
```

### `POST /api/tts`
Text → MP3 audio stream.

```json
{ "text": "नमस्कार", "lang": "hi" }
```

---

## 📚 Knowledge base

`app/resources/schemes_kb.csv` holds question–answer pairs with answers in three languages:

| Column | Description |
|---|---|
| `Scheme_ID` | e.g. `PMKISAN`, `PMFBY`, `KCC`, `PKVY`, `PMKSY`, `SHC`, `ENAM` |
| `Question_EN` | Question used for semantic search |
| `Answer_EN` / `Answer_HI` / `Answer_MR` | Verified answers |
| `Category` | Topic, e.g. *Income Support* |
| `Source_Link` | Official source URL |

To add schemes, append rows and delete `app/chroma_db/` so it is re-indexed on the next start.

---

## ⚠️ Known limitations

- Answers are AI-generated. Disease treatments and prices are indicative — farmers should confirm with a local Krishi Vigyan Kendra or agriculture officer before acting.
- Photo diagnosis needs a machine that can run an 11B vision model through Ollama.
- The frontend calls `http://127.0.0.1:5000` directly, so the backend must run on the same machine.
- Mandi price coverage depends on what the data.gov.in dataset has for that commodity and market.

---

## 🛣️ Roadmap

- WhatsApp / SMS channel for farmers without smartphones
- More languages (Gujarati, Kannada, Telugu, Punjabi)
- Weather-based sowing and irrigation alerts
- Larger scheme knowledge base, including state-level schemes
- Deployable Docker image

---

## 🤝 Contributing

Contributions are welcome. Fork the repo, create a feature branch, and open a pull request describing your change.

---

## 🙏 Acknowledgements

- [Groq](https://groq.com) for fast Llama 3.3 inference
- [Ollama](https://ollama.com) and Meta's Llama 3.2 Vision
- [Open Government Data Platform India](https://data.gov.in) for mandi price data
- [ChromaDB](https://www.trychroma.com) and [Sentence-Transformers](https://www.sbert.net)
