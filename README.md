AI FAQ Chatbot (Streamlit + RAG + Sentence Transformers)
📌 Overview

This project is an AI-powered FAQ Chatbot that uses semantic search and Retrieval-Augmented Generation (RAG) to provide intelligent, context-aware answers. 
It is built with Streamlit for the UI and Sentence Transformers for understanding user queries.
Instead of simple keyword matching, the chatbot understands the meaning of questions and returns the most relevant answers from a custom FAQ dataset.

🚀 Features
Semantic search using Sentence Transformers
Intelligent FAQ matching (not just keyword-based)
Fast response using precomputed embeddings
RAG-style response generation (retrieval + optional LLM support)
Interactive chat interface using Streamlit
User feedback system (Helpful / Not helpful)
Chat history support
Suggested questions for quick interaction



🏗️ Tech Stack
Python 
Streamlit 
Sentence Transformers 
PyTorch 
Transformers (optional for LLM integration)

⚙️ How It Works
FAQ questions are embedded using Sentence Transformer model
User input is converted into vector embeddings
Cosine similarity is used to find the closest match
If confidence is high → direct FAQ answer is returned
If confidence is low → retrieved context is used for AI-style response (RAG)
