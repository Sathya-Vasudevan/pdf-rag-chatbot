# PDF Question Answering Chatbot using RAG

## Project Overview

This project is a PDF-based Question Answering Chatbot built using Retrieval-Augmented Generation (RAG).

It allows users to upload a PDF document and ask questions about its contents. The application retrieves relevant information from the document and uses a locally running AI model to generate answers based on the retrieved content.

## Application Screenshots

### Home Page

![PDF RAG Chatbot Home Page](screenshots/home-page.png)

### Chatbot Answer

![PDF RAG Chatbot Answer](screenshots/chatbot-answer.png)

## Features

- Upload and process PDF documents.
- Extract and divide PDF text into smaller chunks.
- Generate text embeddings using SentenceTransformers.
- Store and retrieve document embeddings using ChromaDB.
- Generate answers using Ollama and Llama 3.2.
- Verify whether retrieved context supports the question.
- Display relevant source passages and PDF page numbers.
- Support follow-up questions using conversation history.
- Download chat history as a text file.
- Clear previous conversations.

## Technologies Used

- Python
- Streamlit
- ChromaDB
- SentenceTransformers
- Ollama
- Llama 3.2
- Retrieval-Augmented Generation (RAG)

## How It Works

1. The user uploads a PDF document.
2. The application extracts text from the PDF.
3. The extracted text is divided into smaller chunks.
4. SentenceTransformers converts the chunks into embeddings.
5. ChromaDB stores the embeddings for semantic search.
6. When a user asks a question, the application retrieves relevant document passages.
7. A context verification step checks whether the retrieved information supports the question.
8. Ollama generates an answer using the retrieved context.
9. The answer and its source references are displayed to the user.

## Installation and Setup

### Prerequisites

- Python 3.9 or later
- Ollama
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/Sathya-Vasudevan/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### Step 2: Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install and download the AI model

Install Ollama from https://ollama.com/

Download the Llama 3.2 model:

```bash
ollama pull llama3.2
```

Make sure Ollama is running before starting the application.

### Step 5: Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the chatbot.

## Project Limitations

- Ollama must be installed and running locally.
- The application requires Python and its dependencies.
- Answer quality depends on the PDF content and retrieval results.
- The application is currently designed for local use.

## Future Improvements

- Deploy the chatbot as an online application.
- Improve document retrieval accuracy.
- Support multiple document formats.

## Author

Developed as a portfolio project to explore Python, AI, semantic search and Retrieval-Augmented Generation.

