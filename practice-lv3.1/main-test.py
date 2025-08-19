# rag_query.py
import os, json, argparse
import numpy as np
from openai import OpenAI

try:
    import faiss
    _HAS_FAISS = True
except:
    _HAS_FAISS = False

client = OpenAI(api_key="UPSTAGE_API_KEY", base_url="https://api.upstage.ai/v1")

def load_index(prefix):
    with open(prefix + "_docs.json","r",encoding="utf-8") as f:
        docs = json.load(f)
    if _HAS_FAISS:
        idx = faiss.read_index(prefix + ".faiss")
        return idx, docs
    else:
        embs = np.load(prefix + "_embs.npy")
        return embs, docs

def embed_query(q, model="embedding-query"):
    resp = client.embeddings.create(input=q, model=model)
    v = np.array(resp.data[0].embedding, dtype=np.float32)
    v = v / (np.linalg.norm(v)+1e-12)
    return v

def retrieve(query, index_obj, docs, top_k=5):
    qv = embed_query(query)
    if _HAS_FAISS:
        D, I = index_obj.search(qv.reshape(1,-1), top_k)
        idxs = I[0].tolist()
    else:
        sims = (index_obj @ qv).astype(float)
        idxs = list(np.argsort(-sims)[:top_k])
    return [(i, docs[i]) for i in idxs if i < len(docs)]

def make_prompt(retrieved, user_q):
    pieces = []
    for i,doc in retrieved:
        pieces.append(f"[DOC {i}]\n{doc}")
    ctx = "\n\n".join(pieces)
    return f"### Retrieved context:\n{ctx}\n\n### Question:\n{user_q}\n\nAnswer based only on the context above. If not answerable, say you don't know."

def stream_answer(prompt, model="solar-pro2"):
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role":"system","content":"You are a helpful assistant."},
                  {"role":"user","content":prompt}],
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        # some clients expose .content, some dict-like; handle both
        c = getattr(delta, "content", None) if not isinstance(delta, dict) else delta.get("content")
        if c is not None:
            print(c, end="", flush=True)
    print()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index_prefix", default="rag_index")
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--query", default=None)
    args=p.parse_args()
    idx, docs = load_index(args.index_prefix)
    if args.query is None:
        q = input("Question> ")
    else:
        q = args.query
    retr = retrieve(q, idx, docs, top_k=args.top_k)
    prompt = make_prompt(retr, q)
    stream_answer(prompt)

if __name__=="__main__":
    main()

#python main-test.py --query "2025년 기준 대통령의 이름은?"