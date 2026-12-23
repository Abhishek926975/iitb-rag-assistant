# 🎓 IIT Bombay RAG Assistant

An AI-powered conversational assistant that helps users explore information about IIT Bombay and Techfest through document-based Retrieval-Augmented Generation (RAG).

Built with Python, Streamlit, ChromaDB, and Sarvam AI, this project combines intelligent document retrieval, LLM-powered responses, and multilingual voice interaction to make information more accessible.

## ✨ Features

- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from a custom knowledge base before generating answers.
- **Document Processing:** Supports PDF, TXT, and Markdown files.
- **Semantic Search:** Uses ChromaDB for storing document embeddings and retrieving relevant content.
- **AI Agent:** Uses LLM function calling to decide when and how to search the knowledge base.
- **Source-Based Responses:** Provides document references to make answers easier to verify.
- **Voice Interaction:** Ask questions using voice input and listen to AI-generated responses.
- **Multilingual Support:** Supports English, Hindi, Gujarati, Marathi, Tamil, Telugu, Bengali, Punjabi and other Indian languages through Sarvam AI.
- **Interactive UI:** A Streamlit-based chat interface with agent-step visibility and document re-indexing.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Streamlit | Interactive web interface |
| ChromaDB | Vector database |
| OpenAI SDK | LLM integration and tool calling |
| Sarvam AI | Speech-to-text and text-to-speech |
| PyPDF | PDF text extraction |
| Python-dotenv | Environment variable management |

## 🏗️ Project Architecture

The application follows a document-based RAG pipeline:

1. **Document Ingestion:** Reads PDF, TXT and Markdown files from the `docs/` directory.
2. **Text Chunking:** Splits documents into smaller chunks with overlapping context.
3. **Vector Storage:** Stores document chunks and embeddings in a persistent ChromaDB collection.
4. **User Query:** Accepts questions through text or voice input.
5. **Retrieval:** The AI agent uses semantic search to retrieve relevant document chunks.
6. **Response Generation:** The LLM generates an answer grounded in retrieved information.
7. **Voice Output:** Sarvam AI converts the generated response into speech when voice functionality is enabled.

## 📂 Project Structure

```text
iitb-rag-assistant/
│
├── docs/               # Knowledge base documents
│
├── app.py              # Streamlit application
├── rag_agent.py        # RAG pipeline and AI agent
├── sarvam_voice.py     # Speech-to-text and text-to-speech
├── check_setup.py      # Setup verification
│
├── requirements.txt    # Python dependencies
├── .env                # API configuration (not committed)
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Abhishek926975/iitb-rag-assistant.git

cd iitb-rag-assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=your_llm_base_url
LLM_MODEL=your_llm_model

SARVAM_API_KEY=your_sarvam_api_key
```

- `LLM_API_KEY`: API key for your LLM provider.
- `LLM_BASE_URL`: OpenAI-compatible API endpoint.
- `LLM_MODEL`: Model identifier.
- `SARVAM_API_KEY`: Required for voice features.

**Note:** Text-based chat requires LLM configuration. Sarvam AI credentials are optional if you only want to use text chat.

### 5. Add Knowledge Base Documents

Place your IIT Bombay and Techfest-related PDF, TXT, or Markdown documents inside the `docs/` directory.

The application automatically indexes documents when the knowledge base is empty.

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to start interacting with the assistant.

## 🎙️ Voice Capabilities

The project integrates Sarvam AI for voice interaction.

- Speech-to-Text (STT): Converts spoken questions into text.
- Text-to-Speech (TTS): Converts AI-generated answers into audio.
- Language Detection: Supports automatic language detection and language-specific responses.
- Audio Responses: Allows users to listen to generated answers.

Voice recordings are limited to 30 seconds per request.

## 🔐 Environment & Security

- Keep API keys inside your local `.env` file.
- Never commit API credentials or sensitive configuration.
- The `.env` file should be included in `.gitignore`.
- The `chroma_db/` directory contains locally persisted vector data.

## 🎯 Project Objective

The goal of this project is to demonstrate how Retrieval-Augmented Generation can make institutional information easier to access through conversational AI.

By combining semantic search, LLM-based agents, and multilingual voice technology, this assistant provides a more natural way to explore information about IIT Bombay and Techfest.

## 👨‍💻 Author

**Abhishek Singh**

B.Tech CSE – Artificial Intelligence & Machine Learning

- GitHub: [@Abhishek926975](https://github.com/Abhishek926975)
- LinkedIn: [Abhishek Singh](https://www.linkedin.com/in/abhishek-singh-20883b337/)

---

⭐ If you find this project interesting, consider giving the repository a star!
