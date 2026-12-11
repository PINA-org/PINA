import pytest
import torch
from torch_geometric.nn.aggr import AttentionalAggregation
from pina.model.block.attention import ScoreAggregation, gated_sum, gated_mean
from pina.model.block.message_passing import MeshGraphNetBlock

# Data for testing
n_nodes, n_edges, dim, value_dim = 10, 30, 8, 4
index = torch.randint(0, n_nodes - 1, (n_edges,))  # last node: no messages
messages = torch.rand(n_edges, dim)


def test_constructor():

    ScoreAggregation(torch.nn.Linear(dim, 1))
    ScoreAggregation(
        torch.nn.Linear(dim, 1),
        torch.nn.Linear(dim, value_dim),
        normalization=gated_sum,
    )


@pytest.mark.parametrize("leading", [(), (3,)])
@pytest.mark.parametrize("normalization", [None, gated_sum, gated_mean])
def test_forward(leading, normalization):

    kwargs = {} if normalization is None else {"normalization": normalization}
    aggr = ScoreAggregation(
        torch.nn.Linear(dim, 1), torch.nn.Linear(dim, value_dim), **kwargs
    )
    x = torch.rand(*leading, n_edges, dim)
    out = aggr(x, index, dim_size=n_nodes)
    assert out.shape == (*leading, n_nodes, value_dim)

    # Nodes without messages receive zero
    assert torch.all(out[..., -1, :] == 0)


@pytest.mark.parametrize("score_dim", [1, value_dim])
@pytest.mark.parametrize("use_value", [False, True])
def test_attentional_aggregation(score_dim, use_value):

    # Same modules: same output as AttentionalAggregation
    value = torch.nn.Linear(dim, value_dim) if use_value else None
    out_dim = value_dim if use_value else dim
    score = torch.nn.Linear(dim, 1 if score_dim == 1 else out_dim)
    out = ScoreAggregation(score, value)(messages, index, dim_size=n_nodes)
    expected = AttentionalAggregation(score, value)(
        messages, index, dim_size=n_nodes
    )
    assert torch.allclose(out, expected, atol=1e-6)


def test_message_passing():

    # Passed as aggr to a message-passing block
    block = MeshGraphNetBlock(
        hidden_dim=dim,
        aggr=ScoreAggregation(torch.nn.Linear(dim, 1), normalization=gated_sum),
    )
    x = torch.rand(n_nodes, dim)
    edge_index = torch.randint(0, n_nodes, (2, n_edges))
    edge_attr = torch.rand(n_edges, dim)
    new_x, new_edge_attr = block(x, edge_index, edge_attr)
    assert new_x.shape == x.shape
    assert new_edge_attr.shape == edge_attr.shape


def test_backward():

    aggr = ScoreAggregation(
        torch.nn.Linear(dim, 1), torch.nn.Linear(dim, value_dim)
    )
    x = messages.clone().requires_grad_()
    aggr(x, index, dim_size=n_nodes).sum().backward()
    assert x.grad is not None
    for parameter in aggr.parameters():
        assert parameter.grad is not None
