"""Image similarity search: penultimate-layer embedder, cosine index, metrics.

``models.similarity.index`` and ``models.similarity.metrics`` import only
NumPy and scikit-learn, so the API can load and query a saved index without
PyTorch or the training code. ``models.similarity.pipeline`` builds the index
(``make similarity``).
"""
