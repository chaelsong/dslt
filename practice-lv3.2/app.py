import os
from flask import Flask, request, jsonify, send_from_directory
from importlib.machinery import SourceFileLoader

mt = SourceFileLoader("main_test", "main-test.py").load_module()

app = Flask(__name__, static_folder=".", static_url_path="")

def answer(q, k):
    ctx = mt.retrieve(q, k)
    p = mt.make_prompt(ctx, q)
    r = mt.oai.chat.completions.create(
        model=os.environ.get("CHAT_MODEL", getattr(mt, "LLM", "solar-pro2")),
        messages=[{"role":"user","content":p}],
    )
    return r.choices[0].message.content, ctx

@app.get("/")
def root():
    return send_from_directory(".", "front.html")

@app.post("/ask")
def ask():
    d = request.get_json(force=True)
    q = d.get("q","")
    k = int(d.get("k",5))
    out, ctx = answer(q, k)
    return jsonify({"answer": out, "context": ctx})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

#python app.py
#로컬에서 실행시킨다면 브라우저에서 http://localhost:5000