import os, glob
from openai import OpenAI
from qdrant_client import QdrantClient
try:
    from qdrant_client.http.models import VectorParams, Distance, PointStruct
except:
    from qdrant_client.models import VectorParams, Distance, PointStruct

COL="my_rag"
DOC_DIR="docs_folder"
EMB_PASS="embedding-query"

oai=OpenAI(api_key="UPSTAGE_API_KEY",
           base_url="https://api.upstage.ai/v1")
qdr=QdrantClient(url="QDRANT_URL",
                 api_key="QDRANT_API_KEY")

files=sorted(glob.glob(f"{DOC_DIR}/*.txt"))
texts=[open(p,encoding="utf-8").read().strip() for p in files]

def embed_batch(ts):
    r=oai.embeddings.create(input=ts, model=EMB_PASS)
    return [d.embedding for d in r.data]

v0=embed_batch(texts[:1])[0]
dim=len(v0)
if not qdr.collection_exists(COL):
    qdr.create_collection(COL, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

bid, bs = 0, 128
for i in range(0, len(texts), bs):
    chunk=texts[i:i+bs]
    vecs=embed_batch(chunk)
    pts=[PointStruct(id=bid+j, vector=vecs[j], payload={"text":chunk[j], "file":files[i+j]}) for j in range(len(chunk))]
    qdr.upsert(COL, points=pts, wait=True)
    bid+=len(chunk)

print("OK", COL, len(texts))
