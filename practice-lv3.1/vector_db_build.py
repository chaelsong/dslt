# index_builder.py
import os, json, argparse, math
import numpy as np
from openai import OpenAI

try:
    import faiss
    _HAS_FAISS = True
except:
    _HAS_FAISS = False

client = OpenAI(api_key="UPSTAGE_API_KEY", base_url="https://api.upstage.ai/v1")

def load_docs(path):
    if os.path.isdir(path):
        docs=[]
        for fn in os.listdir(path):
            if fn.lower().endswith(".txt"):
                with open(os.path.join(path,fn),"r",encoding="utf-8") as f:
                    text=f.read().strip()
                    if text: docs.append(text)
        return docs
    else:
        with open(path,"r",encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

def batch_embed(texts, model="embedding-query", batch_size=32):
    embs=[]
    for i in range(0,len(texts),batch_size):
        chunk=texts[i:i+batch_size]
        resp = client.embeddings.create(input=chunk, model=model)
        for d in resp.data:
            embs.append(np.array(d.embedding, dtype=np.float32))
    return np.vstack(embs)

def normalize_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms==0]=1
    return x / norms

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)        # txt file (one doc per line) or folder of .txt
    p.add_argument("--out_prefix", default="rag_index")
    args = p.parse_args()
    docs = load_docs(args.input)
    embs = batch_embed(docs)
    embs = normalize_rows(embs).astype(np.float32)
    dim = embs.shape[1]
    if _HAS_FAISS:
        idx = faiss.IndexFlatIP(dim)
        idx.add(embs)
        faiss.write_index(idx, args.out_prefix + ".faiss")
    else:
        np.save(args.out_prefix + "_embs.npy", embs)
    with open(args.out_prefix + "_docs.json","w",encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False)
    print("saved:", args.out_prefix)

if __name__=="__main__":
    main()

#python vector_db_build.py --input docs_folder