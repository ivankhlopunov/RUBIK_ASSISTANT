
import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

required = [
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_MODEL",
    "LLM_MODEL"
]

for variable in required:
    if not os.getenv(variable):
        raise ValueError(f"В файле .env не задан параметр {variable}")


embedding_client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["EMBEDDING_BASE_URL"],
    timeout=60
)

llm_client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    timeout=120
)


def load_index():
    with open("index.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("records", data.get("chunks", []))

    if not data:
        raise ValueError("Индекс пуст или имеет неизвестную структуру.")

    return data


def get_embedding(text):
    response = embedding_client.embeddings.create(
        model=os.environ["EMBEDDING_MODEL"],
        input=[text]
    )

    return response.data[0].embedding


def cosine(vector1, vector2):
    vector1 = np.array(vector1)
    vector2 = np.array(vector2)

    denominator = np.linalg.norm(vector1) * np.linalg.norm(vector2)

    if denominator == 0:
        return 0.0

    return float(np.dot(vector1, vector2) / denominator)


def get_text(record):
    return record.get("text") or record.get("content") or ""


def get_source(record):
    return (
        record.get("source")
        or record.get("title")
        or record.get("url")
        or "Источник не указан"
    )


def search(question, index, top_k=3):
    question_embedding = get_embedding(question)

    results = []

    for record in index:
        if "embedding" not in record:
            continue

        similarity = cosine(
            question_embedding,
            record["embedding"]
        )

        results.append((similarity, record))

    results.sort(key=lambda item: item[0], reverse=True)

    return results[:top_k]


def answer(prompt):
    response = llm_client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты учебный помощник по сборке кубика Рубика 3x3. "
                    "Отвечай по-русски. Не выдумывай алгоритмы и факты. "
                    "Если материалов недостаточно, прямо скажи об этом."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    )

    message = response.choices[0].message

    if message.content and message.content.strip():
        return message.content.strip()

    print("\nDEBUG:", message.model_dump())

    return "Модель не вернула текстовый ответ."


def main():
    index = load_index()

    question = input("Введите вопрос: ").strip()

    if not question:
        print("Вопрос не может быть пустым.")
        return

    results = search(question, index)

    if not results:
        print("Не удалось найти фрагменты в индексе.")
        return

    print("\n=== ТРИ НАЙДЕННЫХ ФРАГМЕНТА ===")

    context_parts = []

    for similarity, record in results:
        fragment_id = record.get("id", "Без ID")
        source = get_source(record)
        content = get_text(record)

        print(f"\n{fragment_id} | сходство: {similarity:.3f}")
        print(source)
        print(content)

        context_parts.append(
            f"Источник: {source}\nМатериал: {content}"
        )

    no_rag_prompt = (
        "Ответь на вопрос пользователя, используя свои знания. "
        "Не выдумывай факты и алгоритмы.\n\n"
        f"Вопрос: {question}"
    )

    rag_prompt = (
        "Ответь на вопрос пользователя, используя предоставленные "
        "фрагменты базы знаний. Не добавляй неподтверждённые "
        "алгоритмы и факты. Если информации недостаточно, "
        "прямо укажи на это.\n\n"
        "Фрагменты базы знаний:\n\n"
        + "\n\n".join(context_parts)
        + "\n\nВопрос: "
        + question
    )

    print("\n=== ОТВЕТ БЕЗ RAG ===")
    print(answer(no_rag_prompt))

    print("\n=== ОТВЕТ С RAG ===")
    print(answer(rag_prompt))


if __name__ == "__main__":
    main()
