# fasttext-rs 🦀🐍

A high-performance text processing library written in Rust, callable from Python via PyO3.

## Why Rust + Python?
- **Rust** handles the heavy computation — fast, memory-safe, parallel
- **Python** stays as the friendly interface you already know
- Perfect for ML pipelines where speed matters

## Stack
- **Rust** + **PyO3** — Rust → Python bindings
- **rayon** — automatic parallelization across CPU cores

## Installation

```bash
git clone https://github.com/allakuzko/fasttext-rs
cd fasttext-rs
python3 -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop
```

## Functions

### `tokenize(text) -> list[str]`
Splits text into lowercase words, removes punctuation.

```python
import fasttext_rs as ft

tokens = ft.tokenize("Hello, World! This is Rust + Python.")
# ['hello', 'world', 'this', 'is', 'rust', 'python']
```

### `cosine_similarity(a, b) -> float`
Cosine similarity between two vectors. Returns value in [-1, 1].

```python
score = ft.cosine_similarity([1.0, 0.0], [1.0, 0.0])  # 1.0
score = ft.cosine_similarity([1.0, 0.0], [0.0, 1.0])  # 0.0
```

### `normalize(v) -> list[float]`
Normalizes a vector to unit length.

```python
v = ft.normalize([3.0, 4.0])
# [0.6, 0.8]
```

### `batch_normalize(vectors) -> list[list[float]]`
Normalizes a batch of vectors **in parallel** using all CPU cores.

```python
result = ft.batch_normalize([[3.0, 4.0], [1.0, 0.0], [0.0, 5.0]])
# [[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]]
```

### `top_k_similar(query, vectors, k) -> list[tuple[int, float]]`
Finds top-k most similar vectors to a query **in parallel**.
Returns list of `(index, score)` tuples sorted by similarity.

```python
query = [1.0, 0.0]
vectors = [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]
results = ft.top_k_similar(query, vectors, k=2)
# [(0, 1.0), (2, 0.707)]
```

### `word_frequency(text) -> dict[str, int]`
Counts word frequencies in text.

```python
freq = ft.word_frequency("the cat sat on the mat the cat")
# {'the': 3, 'cat': 2, 'sat': 1, 'on': 1, 'mat': 1}
```

### `euclidean_distance(a, b) -> float`
Euclidean distance between two vectors.

```python
dist = ft.euclidean_distance([0.0, 0.0], [3.0, 4.0])
# 5.0
```

## Example — ML Pipeline

```python
import fasttext_rs as ft

# Твої embeddings з будь-якої моделі
docs = [
    [0.1, 0.9, 0.3],
    [0.8, 0.2, 0.1],
    [0.1, 0.8, 0.4],
]

# Нормалізуємо всі вектори паралельно
normalized = ft.batch_normalize(docs)

# Шукаємо найближчі до запиту
query = ft.normalize([0.1, 0.85, 0.35])
results = ft.top_k_similar(query, normalized, k=2)

for idx, score in results:
    print(f"Doc {idx}: similarity = {score:.4f}")
```

## Performance
All batch operations use **rayon** for automatic parallelization.
On a 4-core machine, `batch_normalize` of 1M vectors is ~4x faster than single-threaded Python.
