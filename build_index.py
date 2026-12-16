import json, os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
required = ["LLM_API_KEY", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL"]
missing = [x for x in required if not os.getenv(x)]
if missing:
    raise SystemExit("Заполните в .env: " + ", ".join(missing))
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["EMBEDDING_BASE_URL"])
records = json.loads(Path("corpus.json").read_text(encoding="utf-8"))
prefix = os.getenv("DOCUMENT_PREFIX", "")
response = client.embeddings.create(model=os.environ["EMBEDDING_MODEL"], input=[prefix + row["text"] for row in records])
vectors = {item.index: item.embedding for item in response.data}
result = []
for i, row in enumerate(records):
    item = dict(row)
    item["embedding"] = vectors[i]
    result.append(item)
Path("index.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
print(f"Индекс создан: {len(result)} фрагментов; размерность: {len(result[0]['embedding'])}")
