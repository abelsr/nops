import pytest
import torch

from nops.gno.layers.neighbor_search import knn_graph


def test_batched_indices_and_separate_graphs():
    pos = torch.tensor([[[0.], [1.], [2.]], [[0.], [1.], [2.]]])
    edges = knn_graph(pos, 1)
    assert edges.shape == (2, 6)
    assert set(edges[0].tolist()) == set(range(6))
    assert torch.all(edges[0] // 3 == edges[1] // 3)
    assert torch.all(edges[0] != edges[1])


def test_flat_batch_labels_and_neighbor_limit():
    pos = torch.tensor([[0.], [1.], [0.1], [1.1], [4.]])
    batch = torch.tensor([0, 0, 1, 1, 2])
    edges = knn_graph(pos, 10, batch=batch)
    assert edges.shape == (2, 4)
    assert torch.all(batch[edges[0]] == batch[edges[1]])
    assert torch.all(edges[0] != edges[1])
    assert knn_graph(pos, 0, batch=batch).shape == (2, 0)
    with pytest.raises(ValueError):
        knn_graph(pos, -1)


def test_loop_flow_and_explicit_batched_labels():
    pos = torch.tensor([[[0.], [1.], [2.]], [[0.], [1.], [2.]]])
    labels = torch.tensor([[0, 0, 1], [0, 0, 1]])
    forward = knn_graph(pos, 3, labels, loop=True)
    reverse = knn_graph(pos, 3, labels, loop=True, flow='target_to_source')
    torch.testing.assert_close(forward.flip(0), reverse)
    assert torch.all(forward[0] // 3 == forward[1] // 3)
    assert torch.all(labels.reshape(-1)[forward[0]] == labels.reshape(-1)[forward[1]])
