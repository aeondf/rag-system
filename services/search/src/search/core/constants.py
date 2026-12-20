# Вектор именованный: на этапе 4 рядом появится sparse-вектор для BM25.
DENSE_VECTOR = "dense"

# Вектор 4096 float в JSON занимает около 80 КБ, REST Qdrant принимает до 32 МБ за запрос.
QDRANT_UPSERT_BATCH_SIZE = 64
