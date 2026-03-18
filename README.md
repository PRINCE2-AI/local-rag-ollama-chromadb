# 📄 Local RAG with Ollama & ChromaDB

A fully local, privacy-focused Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, **ChromaDB**, and **Ollama**. This app allows you to upload any PDF document and ask questions about its content—without sending your data to any external APIs.

## 🌟 Features
* **100% Local & Private:** No API keys required. All data processing and inference happen locally on your machine.
* **Document Processing:** Effortlessly upload and parse PDF files.
* **Smart Chunking:** Uses `RecursiveCharacterTextSplitter` for optimal context window management.
* **Advanced Embeddings:** Utilizes the highly efficient `nomic-embed-text-v2-moe` model for vector embeddings.
* **Fast Retrieval:** Powered by **ChromaDB** for quick and accurate semantic search.
* **Interactive UI:** Built with Streamlit for a clean, user-friendly chat interface.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **Framework:** LangChain (`langchain-core`, `langchain-community`)
* **Vector Store:** ChromaDB
* **LLM:** LLaMA 3.2 (via Ollama)
* **Embeddings:** Nomic Embed Text v2 (via Ollama)

## 🚀 Prerequisites

Before running this project, ensure you have the following installed:
1. **Python 3.9+**
2. **Ollama:** Download and install from [ollama.com](https://ollama.com/)

**Important:** You must pull the required models into your local Ollama instance before running the app. Open your terminal and run:
```bash
ollama pull llama3.2:latest
ollama pull nomic-embed-text-v2-moe:latest