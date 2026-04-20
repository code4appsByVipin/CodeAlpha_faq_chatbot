import streamlit as st
from sentence_transformers import SentenceTransformer, util
import torch
import os
from datetime import datetime

# ====================== FAQs (Customize here) ======================
FAQS = [
    {"question": "What is Grok?", "answer": "Grok is a helpful and maximally truthful AI built by xAI..."},
    {"question": "Who created Grok?", "answer": "Grok was created by xAI, founded by Elon Musk..."},
    {"question": "How can I access Grok?", "answer": "You can use Grok on grok.x.ai, x.com, or the mobile apps."},
    {"question": "Is Grok free?", "answer": "Basic usage is free. Advanced features require X Premium+ or SuperGrok."},
    {"question": "Can Grok generate images?", "answer": "Yes! Just describe what you want and I'll generate it using Grok Imagine."},
    # Add more FAQs as needed...
]

# ====================== Load Models ======================
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')  # Fast & accurate for semantic search
    return embedder

embedder = load_models()

# Pre-compute embeddings for all FAQ questions
faq_questions = [faq["question"] for faq in FAQS]
faq_answers = [faq["answer"] for faq in FAQS]
faq_embeddings = embedder.encode(faq_questions, convert_to_tensor=True)

# ====================== RAG + LLM Helper ======================
def get_response(user_query: str, top_k: int = 3, threshold: float = 0.65):
    if not user_query.strip():
        return "Please ask a question! 😊"
    
    # Encode user query
    query_embedding = embedder.encode(user_query, convert_to_tensor=True)
    
    # Semantic search
    cosine_scores = util.cos_sim(query_embedding, faq_embeddings)[0]
    top_results = torch.topk(cosine_scores, k=top_k)
    
    best_score = top_results.values[0].item()
    retrieved_context = ""
    
    for score, idx in zip(top_results.values, top_results.indices):
        if score.item() > 0.4:  # Only include reasonably relevant FAQs
            retrieved_context += f"Q: {faq_questions[idx]}\nA: {faq_answers[idx]}\n\n"
    
    # High confidence → Return direct FAQ answer
    if best_score >= threshold:
        best_idx = top_results.indices[0]
        return f"**Best Match:** {faq_questions[best_idx]}\n\n{faq_answers[best_idx]}"
    
    # Medium/Low confidence → Use LLM to generate better answer (RAG)
    if retrieved_context:
        try:
            # For Groq (fast & free tier available) - replace with your API key
            # For completely local: use Ollama with llama3.2
            # Here we show Groq example. Uncomment and set GROQ_API_KEY in secrets.
            
            # from groq import Groq
            # client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            # 
            # prompt = f"""You are a helpful FAQ assistant. Use ONLY the provided FAQ information to answer the user's question.
            # If the info is insufficient, say so politely.
            #
            # FAQs:
            # {retrieved_context}
            #
            # User Question: {user_query}
            # Answer naturally and concisely:"""
            #
            # response = client.chat.completions.create(
            #     model="llama-3.3-70b-versatile",
            #     messages=[{"role": "user", "content": prompt}],
            #     temperature=0.3,
            #     max_tokens=400
            # )
            # return response.choices[0].message.content
            
            # Fallback response when Groq is not configured
            return f"I found some related information:\n\n{retrieved_context}\n\nWould you like me to explain any of these in more detail?"
            
        except:
            return f"Here are the most relevant FAQs I found:\n\n{retrieved_context}"
    
    return "Sorry, I couldn't find a good match in the FAQs. Could you please rephrase your question?"

# ====================== Streamlit UI ======================
st.set_page_config(page_title="Advanced FAQ Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 Advanced FAQ Chatbot")
st.caption("Powered by Sentence Transformers + Hybrid RAG | Smart • Contextual • Helpful")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Suggested questions (optional but user-friendly)
suggested = ["What is Grok?", "How do I access Grok?", "Is Grok free to use?", "Can Grok generate images?"]

if st.button("Show Suggested Questions"):
    cols = st.columns(len(suggested))
    for i, q in enumerate(suggested):
        if cols[i].button(q, key=f"sug_{i}"):
            st.session_state.messages.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = get_response(q)
                    st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()

# User input
if prompt := st.chat_input("Ask me anything about Grok..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Finding the best answer..."):
            response = get_response(prompt)
            st.markdown(response)
            
            # Optional feedback buttons
            col1, col2 = st.columns([1, 1])
            if col1.button("👍 Helpful", key=f"help_{len(st.session_state.messages)}"):
                st.success("Thank you for your feedback!")
            if col2.button("👎 Not helpful", key=f"not_{len(st.session_state.messages)}"):
                st.info("Sorry about that. We'll improve!")
    
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.header("About")
    st.write("This chatbot combines **semantic search** with **RAG** for accurate and natural answers.")
    st.write("• High confidence → Direct FAQ")
    st.write("• Lower confidence → AI-generated response using retrieved FAQs")
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.caption(f"Built on {datetime.now().strftime('%Y-%m-%d')}")
