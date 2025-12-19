# <center><font color='blue'> Building a Local RAG - HR Policy Q&A Bot</font></center>
### Python + Embeddings + Ollama  
### Fast, Fun, Hands-On
#### • 100% Local
#### • Secure 
#### • Hands-On

## What We Are Building Today

A **HR Policy Q&A Bot** that can:

- Read a local company policy  
- Understand it using **embeddings** (*What are embeddings?*)
- Retrieve the most relevant sections  
- Answer questions **using only your policy’s content**  
- Run fully **offline** using a local LLM (Ollama)

### This is the foundation of real-world enterprise AI systems.

## Why Not Just Use online tools like ChatGPT?

- LLMs **don’t know your internal documents** and we **<font color='red'>MUST NOT SHARE THEM</font>**
- LLMs may **hallucinate**
- Policies are often **long and hard to search**

### RAG solves this:

- Gives the LLM access to your data
- Retrieves only relevant chunks
- Produces accurate, grounded answers

## What is RAG?

**RAG = Retrieval + Augmented Generation**

1. Retrieve the text relevant to the question  
2. Give it to the LLM  
3. LLM answers **only from that text** (*So simple, yet so amazing*)

### This keeps answers factual, controlled, and explainable.

# <center><font color='blue'>LIVE DEMO</font></center>
## <center>Let's build the RAG bot step-by-step in Python.</center>

## Install dependencies (run once)

We will understand purpose of each of these imports soon.
# For creating embeddings
!pip install -q sentence-transformers 

# Import the embedding model class
from sentence_transformers import SentenceTransformer 
# Import NumPy for vector operations (similarity calculation)
import numpy as np 
# for calling ollama
import subprocess  

print("Ready.")
## RAG Workflow

Text / PDF  
⬇️ Chunking  
⬇️ Embeddings  
⬇️ Vector Search  
⬇️ Top Chunks  
⬇️ LLM (Ollama)  
⬇️ Final Answer
## 📄 Step 1 — Load Policy Text

We load the policy from simple text block. For sake of simplicity.

RAG works the same whether:
- You paste text
- You load from PDF
- You use a `.txt` or `.docx` file

policy_text = """
Leave Policy:

1. Annual Leave:
All full-time employees are entitled to 12 days of paid annual leave per calendar year.
Annual leave must be approved by the reporting manager in advance.
Unused annual leave can be carried forward up to a maximum of 45 days.

2. Sick Leave:
Employees are entitled to 12 days of paid sick leave per year.
For absences longer than 2 days, a medical certificate will be required.

3. Casual Leave:
Employees are entitled to 10 days of casual leave per year.
Casual leave can be used for personal errands, emergencies, or short-term needs.

4. Work From Home:
Employees may work from home up to 2 days per week with manager approval.
During work from home, employees must be available on email and chat during core working hours.

5. Public Holidays:
The company follows the list of public holidays published at the beginning of each year.
Employees are not required to work on public holidays unless there is a critical business need.

6. Unpaid Leave:
If employees exhaust their paid leave balance, additional days will be considered as unpaid leave and must be approved by HR and the reporting manager.

Expense Reimbursement Policy:

1. Travel:
Employees can claim reimbursement for work-related travel, including transport and accommodation, as per their grade limits.
All claims must be supported by original bills.

2. Meals:
Employees can claim meal expenses during official travel or client meetings, subject to approval and defined limits.

3. Claim Submission:
All expense claims must be submitted within 30 days of the expense date.
Claims submitted after this period may be rejected.
"""

print("Characters in policy_text:", len(policy_text))
print("\nPreview:\n", policy_text[:500]) # Shows only the first 500 characters
## ✂️ Step 2 — Chunking

Chunking means breaking a long document into smaller pieces (“chunks”) of text.

Why chunk?

- Embeddings work best on shorter text
- Retrieval becomes more accurate
- Overlap ensures continuity

We will:

- Split by words
- Use a fixed chunk size
- Add a little overlap between chunks, so context isn't cut too sharply

def chunk_text(text, chunk_size=80, overlap=20):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        start = end - overlap  # move forward with overlap

    return chunks

chunks = chunk_text(policy_text, chunk_size=80, overlap=20)
print("Number of chunks:", len(chunks))
print("\nFirst chunk:\n", chunks[0])
print("\nSecond chunk:\n", chunks[1])
print("\nFifth chunk:\n", chunks[4])
## 🔢 Step 3 — Embeddings

Embeddings turn text into numbers (vectors)  
that capture **meaning**, not just words. Makes it understandable to machine.

Similar meaning → similar vectors.

We'll use:  
**all-MiniLM-L6-v2** (very fast + local)

These embeddings let us:
- Measure similarity between a question and each chunk
- Find the most relevant chunks for any query

# Embedding model name (small and fast)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Name of your local LLM in Ollama
OLLAMA_MODEL_NAME = "llama3"  # make sure you've done: ollama pull llama3

# Load the embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("Embedding model loaded:", EMBEDDING_MODEL_NAME)

# Compute embeddings for all chunks
chunk_embeddings = embedding_model.encode(chunks, convert_to_numpy=True)
print("Embeddings shape:", chunk_embeddings.shape) # Shape is (number_of_chunks, embedding_dimension).
## 🔍 Step 4 — Retrieving the Right Chunks

For every question:

1. Convert the question to an embedding  
2. Compare with all policy chunk embeddings  
3. Pick the closest matches (Top-K)  

This tells us *where* the answer is.

def retrieve_top_chunks(query, top_k=3):
    """
    Find the top_k most relevant chunks for the given query.
    Uses dot product as a simple similarity measure.
    """
    # 1) Turn query into an embedding
    query_emb = embedding_model.encode([query], convert_to_numpy=True)[0]

    # 2) Compare query with each chunk using dot product
    similarities = np.dot(chunk_embeddings, query_emb)

    # 3) Get indices of top_k highest similarity scores
    top_indices = similarities.argsort()[::-1][:top_k]

    # 4) Build a friendly result list
    results = []
    for i in top_indices:
        results.append({
            "index": i,
            "score": float(similarities[i]),
            "text": chunks[i]
        })
    return results
## 🧱 Step 5 — Build call for the local LLM with Ollama

Now we want to:

1. Take the **question** and the **retrieved chunks**.
2. Build a prompt that gives the model:
   - The context (policy chunks)
   - The question
3. Send that prompt to a **local LLM** using the `ollama` command.

Make sure:
- Ollama is installed.
- You have pulled a model, e.g. `ollama pull llama3`.


def call_ollama(prompt, model_name=OLLAMA_MODEL_NAME):
    """
    Call a local Ollama model and return the generated text.
    Uses UTF-8 decoding to avoid Windows cp1252 issues.
    """
    try:
        result = subprocess.run(
            ["ollama", "run", model_name],
            input=prompt,
            text=True,
            encoding="utf-8",     # force UTF-8 decoding
            errors="replace",     # avoid UnicodeDecodeError
            capture_output=True,
            check=True
        )
        return result.stdout.strip()
    except Exception as e:
        print("Error calling ollama:", e)
        return ""
## 🧠 Step 6 — Final Answer from Local LLM

We use:

**ollama run llama3**

This gives:
- Accurate answers
- Grounded in the retrieved chunks
- No hallucinations
- Fully offline

def build_prompt(query, retrieved_chunks):
    context_parts = [r["text"] for r in retrieved_chunks]
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
        You are a helpful assistant that answers questions about a company's leave and expense policy.
        
        Use ONLY the information in the CONTEXT below.
        If the answer is not in the context, say:
        "I don't know, the policy text given does not mention this."
        
        CONTEXT:
        {context}
        
        QUESTION:
        {query}
        
        Answer clearly in 3–5 sentences.
        """
    return prompt.strip()

def answer_question(query, top_k=3):
    retrieved = retrieve_top_chunks(query, top_k=top_k)
    prompt = build_prompt(query, retrieved)
    answer = call_ollama(prompt)
    return answer, retrieved

# Test once
q = "What is Work From Home policy?"
answer, used_chunks = answer_question(q, top_k=3)

print("Q:", q)
print("\nAnswer:\n", answer)
## 🤖 Step 7 – Ask multiple questions (simple loop)

Now we add a very small loop so we can type questions one by one.

- Type a question.
- The bot:
  - Retrieves relevant chunks.
  - Calls the local LLM with those chunks as context.
  - Prints the answer.

Type `exit` to stop.

def chat():
    print("Policy Q&A Bot (type 'exit' to quit)\n")
    while True:
        q = input("You: ")
        if not q:
            continue
        if q.lower().strip() in ("exit", "quit"):
            print("Bye!")
            break

        answer, retrieved = answer_question(q, top_k=3)
        print("\nBot:", answer)
        print("\n(Chunks used)")
        for r in retrieved:
            print(f"- chunk {r['index']} (score={r['score']:.3f})")
        print()

chat()

## RAG Workflow Summary

Text / PDF  
⬇️ Chunking  
⬇️ Embeddings  
⬇️ Vector Search  
⬇️ Top Chunks  
⬇️ LLM (Ollama)  
⬇️ Final Answer

## 🚀 What You Can Build Next
- Read a PDF file as policy document
- Use your notes as RAG for building your personal daily help bot
- Multi-document RAG (multiple policies)
- Use your own domain-specific LLMs
- Add a UI (e.g. Gradio / Streamlit)
