import numpy as np

from github_forecasting.search import HashingEmbedder, IssueDocument


def test_issue_document_combines_title_and_body() -> None:
    issue = IssueDocument("1", "org/repo", "Forecast error", "MAE increased")
    assert issue.text == "Forecast error\nMAE increased"


def test_hashing_embeddings_are_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dimension=64)
    first = embedder.encode(["vector search for GitHub issues"])
    second = embedder.encode(["vector search for GitHub issues"])
    assert first.shape == (1, 64)
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), [1.0])
