import os, argparse
from openai import OpenAI
from qdrant_client import QdrantClient

COL="my_rag"
EMB_Q="embedding-query"
LLM="solar-pro2"

oai=OpenAI(api_key="UPSTAGE_API_KEY", base_url="https://api.upstage.ai/v1")
qdr=QdrantClient(url="QDRANT_URL",
                 api_key="QDRANT_API_KEY")

def embed(q): return oai.embeddings.create(input=q, model=EMB_Q).data[0].embedding
def retrieve(q, k):
    v=embed(q)
    hits=qdr.search(collection_name=COL, query_vector=v, with_payload=True, limit=k)
    return [h.payload["text"] for h in hits]

def make_prompt(ctx, q):
    return "### Context\n" + "\n\n".join(f"[{i}] {t}" for i,t in enumerate(ctx,1)) + f"\n\n### Question\n{q}\n\nAnswer in Korean using only the context. If unknown, say you don't know."

def run(q, k):
    ctx=retrieve(q,k)
    p=make_prompt(ctx,q)
    stream=oai.chat.completions.create(model=LLM, messages=[{"role":"user","content":p}], stream=True)
    for ch in stream:
        c=ch.choices[0].delta.content
        if c: print(c, end="", flush=True)
    print()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--q", default=None)
    ap.add_argument("--k", type=int, default=3)
    a=ap.parse_args()
    run(a.q or input("Q> "), a.k)

#python main-test.py --q "2025년 기준 대통령의 이름은?"