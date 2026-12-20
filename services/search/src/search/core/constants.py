# Вектор именованный: на этапе 4 рядом появится sparse-вектор для BM25.
DENSE_VECTOR = "dense"

# Вектор 4096 float в JSON занимает около 80 КБ, REST Qdrant принимает до 32 МБ за запрос.
QDRANT_UPSERT_BATCH_SIZE = 64

# Предохранители входа. Размер чанка выбирает чанкер, здесь только верхняя граница:
# 8000 символов заметно меньше лимита любой модели-кандидата (text-embedding-3-large: 8191 токен).
MAX_CHUNK_CHARS = 8000
MAX_CHUNKS_PER_REQUEST = 1000
MAX_QUERY_CHARS = 2000
