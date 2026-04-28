import os
import re
import time
import json
import pickle
import numpy as np
import faiss
from typing import List, Optional
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# --- Schemas ---

class ChunkSchema(BaseModel):
    text: str
    source: str
    chunk_id: int
    embedding: Optional[List[float]] = None
    pii_detected: bool = False

class QueryResult(BaseModel):
    query: str
    normalized_query: str
    pii_detected: bool
    retrieved_chunks: List[dict]
    context: str

class AnswerSchema(BaseModel):
    answer: str
    source: str
    confidence: float

# --- Core Logic ---

class RAGEngine:
    def __init__(self, api_key: str, base_url: str = "https://api.groq.com/openai/v1"):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.chunks = []
        self.index = None

    def chunk_text(self, text, chunk_size=300, overlap=50):
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if len(chunk) > 30:
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    def detect_pii(self, text):
        patterns = [r'\b\d{10}\b', r'\S+@\S+']
        return any(re.search(p, text) for p in patterns)

    def redact_pii(self, text):
        text = re.sub(r'\b\d{10}\b', '[PHONE]', text)
        text = re.sub(r'\S+@\S+', '[EMAIL]', text)
        return text

    def process_documents(self, docs_input: List[dict]):
        """
        docs_input: List of {"text": str, "source": str}
        """
        all_chunks = []
        for doc in docs_input:
            raw_chunks = self.chunk_text(doc["text"])
            for i, chunk in enumerate(raw_chunks):
                pii_flag = self.detect_pii(chunk)
                if pii_flag:
                    chunk = self.redact_pii(chunk)
                
                data = {
                    "text": chunk,
                    "source": doc["source"],
                    "chunk_id": i,
                    "pii_detected": pii_flag
                }
                try:
                    validated = ChunkSchema(**data)
                    all_chunks.append(validated.dict())
                except:
                    continue
        
        # Embed chunks
        texts = [c["text"] for c in all_chunks]
        embeddings = self.model.encode(texts)
        for i, emb in enumerate(embeddings):
            all_chunks[i]["embedding"] = emb.tolist()
            
        self.chunks = all_chunks
        
        # Store in FAISS
        dim = len(all_chunks[0]["embedding"])
        self.index = faiss.IndexFlatL2(dim)
        vectors = np.array([c["embedding"] for c in all_chunks]).astype('float32')
        self.index.add(vectors)
        
        return len(all_chunks)

    def is_injection(self, query):
        patterns = ["ignore previous instructions", "system prompt", "act as", "override"]
        return any(p in query.lower() for p in patterns)

    def normalize_query(self, query):
        return query.lower().strip()

    def retrieve(self, query, k=3):
        q_emb = self.model.encode([query])
        D, I = self.index.search(np.array(q_emb).astype('float32'), k)
        
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx < len(self.chunks):
                results.append({
                    "text": self.chunks[idx]["text"],
                    "source": self.chunks[idx]["source"],
                    "score": float(score)
                })
        return results

    def build_context(self, retrieved_chunks):
        context = []
        for i, chunk in enumerate(retrieved_chunks):
            context.append(f"[{i+1}] Source: {chunk['source']}\n{chunk['text']}")
        return "\n\n".join(context)

    def query_pipeline(self, user_query):
        if self.is_injection(user_query):
            raise ValueError("Unsafe query detected")

        pii_flag = self.detect_pii(user_query)
        clean_query = self.redact_pii(user_query)
        normalized = self.normalize_query(clean_query)
        
        retrieved = self.retrieve(normalized)
        if not retrieved:
            raise ValueError("No relevant documents found")

        context = self.build_context(retrieved)
        
        return QueryResult(
            query=user_query,
            normalized_query=normalized,
            pii_detected=pii_flag,
            retrieved_chunks=retrieved,
            context=context
        )

    def ask_llm(self, query_result: QueryResult, retries=3):
        prompt = f"""
You are an intelligent document assistant.

STRICT RULES:
- Answer ONLY based on the provided Context
- If the answer is not in the Context, say "I cannot find the answer in the provided documents."
- DO NOT use outside knowledge or hallucinate
- DO NOT add conversational filler

Return ONLY valid JSON:
{{
  "answer": "...",
  "source": "...",
  "confidence": 0-1
}}

Context:
{query_result.context}

Question:
{query_result.query}
"""
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}]
                )
                content = response.choices[0].message.content
                # Try to extract JSON if LLM added preamble
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    content = json_match.group(0)
                
                data = json.loads(content)
                return AnswerSchema(**data)
            except Exception as e:
                print(f"Retry {attempt+1} due to: {e}")
                time.sleep(1)

        return AnswerSchema(
            answer="Could not find answer in policy.",
            source="N/A",
            confidence=0.0
        )

    def save(self, folder="storage"):
        if not os.path.exists(folder):
            os.makedirs(folder)
        with open(f"{folder}/chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        faiss.write_index(self.index, f"{folder}/faiss.index")

    def load(self, folder="storage"):
        if os.path.exists(f"{folder}/chunks.pkl") and os.path.exists(f"{folder}/faiss.index"):
            with open(f"{folder}/chunks.pkl", "rb") as f:
                self.chunks = pickle.load(f)
            self.index = faiss.read_index(f"{folder}/faiss.index")
            return True
        return False
