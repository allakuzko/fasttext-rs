use pyo3::prelude::*;
use rayon::prelude::*;

// --- Допоміжні функції ---

fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

fn normalize_vec(v: &[f64]) -> Vec<f64> {
    let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 {
        return v.to_vec();
    }
    v.iter().map(|x| x / norm).collect()
}

// --- Python функції ---

/// Токенізація тексту — розбиває на слова і приводить до нижнього регістру
#[pyfunction]
fn tokenize(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphabetic())
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Cosine similarity між двома векторами
#[pyfunction]
fn cosine_similarity(a: Vec<f64>, b: Vec<f64>) -> PyResult<f64> {
    if a.len() != b.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            format!("Vector lengths must match: {} != {}", a.len(), b.len())
        ));
    }
    Ok(cosine_sim(&a, &b))
}

/// Нормалізація одного вектора
#[pyfunction]
fn normalize(v: Vec<f64>) -> Vec<f64> {
    normalize_vec(&v)
}

/// Нормалізація батчу векторів паралельно (використовує всі CPU cores)
#[pyfunction]
fn batch_normalize(vectors: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    vectors.par_iter()
        .map(|v| normalize_vec(v))
        .collect()
}

/// Знаходить top-k найближчих векторів до query
#[pyfunction]
fn top_k_similar(
    query: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    k: usize,
) -> PyResult<Vec<(usize, f64)>> {
    if vectors.is_empty() {
        return Ok(vec![]);
    }

    // Перевіряємо розміри
    for (i, v) in vectors.iter().enumerate() {
        if v.len() != query.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                format!("Vector {} length mismatch: {} != {}", i, v.len(), query.len())
            ));
        }
    }

    // Рахуємо схожість паралельно
    let mut scores: Vec<(usize, f64)> = vectors
        .par_iter()
        .enumerate()
        .map(|(i, v)| (i, cosine_sim(&query, v)))
        .collect();

    // Сортуємо за score
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    scores.truncate(k);

    Ok(scores)
}

/// Підраховує частоту слів у тексті
#[pyfunction]
fn word_frequency(text: &str) -> std::collections::HashMap<String, usize> {
    let mut freq = std::collections::HashMap::new();
    for word in tokenize(text) {
        *freq.entry(word).or_insert(0) += 1;
    }
    freq
}

/// Euclidean distance між двома векторами
#[pyfunction]
fn euclidean_distance(a: Vec<f64>, b: Vec<f64>) -> PyResult<f64> {
    if a.len() != b.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            format!("Vector lengths must match: {} != {}", a.len(), b.len())
        ));
    }
    let dist = a.iter().zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    Ok(dist)
}

// --- Модуль ---

#[pymodule]
fn fasttext_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(cosine_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(batch_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(top_k_similar, m)?)?;
    m.add_function(wrap_pyfunction!(word_frequency, m)?)?;
    m.add_function(wrap_pyfunction!(euclidean_distance, m)?)?;
    Ok(())
}
