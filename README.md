# Rubik Assistant — RAG по кубику Рубика 3×3

1. Установите зависимости: `python -m pip install -r requirements.txt`
2. Создайте `.env` копированием `.env.example`.
3. Заполните выданные преподавателем `LLM_API_KEY`, `LLM_BASE_URL`, `EMBEDDING_MODEL`, `LLM_MODEL`.
4. Постройте индекс: `python build_index.py`
5. Запустите вопросы: `python ask.py`

`corpus.json` содержит 57 фрагментов. `index.json` пока пустой шаблон: реальные векторы создаются только после подключения к API. Не отправляйте файл `.env`.
