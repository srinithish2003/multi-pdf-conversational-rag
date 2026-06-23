#  Multi-PDF Conversational RAG Chatbot

An AI-powered chatbot that allows users to upload multiple PDF documents and interact with them through natural language. Built using Streamlit, LangChain, FAISS, HuggingFace embeddings, and Groq Llama 3.3.

## Features

- Upload and chat with multiple PDFs
- Semantic search using FAISS vector database
- Context-aware conversations with memory
- HuggingFace MiniLM embeddings
- Groq Llama 3.3-70B integration
- Custom chat interface
- Streamlit-based web application

## Tech Stack

### Frontend
- Streamlit

### Document Processing
- PyPDF2

### Text Splitting
- RecursiveCharacterTextSplitter

### Embeddings
- sentence-transformers/all-MiniLM-L6-v2

### Vector Database
- FAISS

### Memory
- ConversationBufferMemory

### LLM
- Groq API

### Model
- llama-3.3-70b-versatile

## Project Structure

```text
.
├── app.py
├── htmlTemplates.py
├── requirements.txt
├── .env
└── README.md
```

## Installation

### Clone the repository

```bash
git clone <repository-url>
cd ChatPDF-main
```

### Create virtual environment

```bash
python -m venv .venv
```

### Activate environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

## Run

```bash
streamlit run app.py
```

## Example Workflow

1. Upload multiple PDF files.
2. Click **Process**.
3. Ask questions about the uploaded documents.
4. Receive context-aware answers.

## Future Improvements

- Source citations
- Metadata support
- Streaming responses
- Persistent vector database
- OCR support for scanned PDFs
- Advanced retrieval techniques
- LangGraph integration
- Agentic RAG

## License

This project is licensed under the MIT License.