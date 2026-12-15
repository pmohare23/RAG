eval_set = [
    ("Why do some coefficients end up exactly zero with a penalty?", "produce sparse models"),
    ("How can I stop a network relying on specific neurons during training?", "Dropout is a regularization method"),
    ("What can I put in place of blank entries in a column?", "Median imputation"),
    ("How are attention weights computed from queries and keys?", "Scaled dot-product attention"),
    ("What goes wrong when test information sneaks into training?", "Data leakage occurs"),
    ("How should I split data that is ordered in time?", "chronological splitting"),
    ("How do I compress many features into a few?", "linear dimensionality reduction"),
    ("What helps an optimizer speed up and oscillate less?", "Momentum can accelerate convergence"),
    ("How do very deep networks let signals skip layers?", "shortcut connections"),
    ("Which normalization works per example instead of per batch?", "normalizes activations across features"),
    ("How does boosting combine learners one after another?", "additive model"),
    ("How can a model be made smaller by using fewer bits?", "lower numerical precision"),
    ("What can I do when gradients become huge?", "Gradient clipping limits"),
    ("What is the first stage of building a large language model?", "Pretraining develops"),
    ("What is the difference between a list and a tuple?", "tuples are immutable"),
    ("How do I write a one-line function without a name?", "anonymous function"),
    ("Why shouldn't a function's default argument be a list?", "Never use mutable default values"),
    ("How can I avoid building a whole list in memory?", "memory-efficient alternatives"),
    ("How do I add behaviour to a function without changing its code?", "A decorator is a callable"),
    ("Why does my wrapped function lose its name?", "name and docstring"),
    ("Where should third-party packages be installed?", "inside a virtual environment"),
    ("How do I re-throw an error from inside an except block?", "bare raise"),
]


def norm(t):
    return " ".join(t.lower().split())


def evaluate(search, k=5):
    hits, rr = 0, 0.0
    for q, phrase in eval_set:
        docs = search(q, k)
        ranks = [i + 1 for i, d in enumerate(docs) if norm(phrase) in norm(d['content'])]
        if ranks:
            hits += 1
            rr += 1 / ranks[0]
    return {'recall@k': hits / len(eval_set), 'mrr': rr / len(eval_set)}
