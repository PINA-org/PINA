import pytest
import torch
from pina.model import FeedForward
from pina.model.block.attention import (
    GraphAttention,
    DotProductScore,
    gated_sum,
    gated_mean,
)

# Data for testing
n_nodes, n_edges, dim, edge_dim, n_heads = 10, 30, 8, 3, 2
edge_index = torch.randint(0, n_nodes, (2, n_edges))
edge_attr = torch.rand(n_edges, edge_dim)


def mlp_attention(**kwargs):
    # Score from both nodes and the edge, value from the sender
    return GraphAttention(
        FeedForward(2 * dim + edge_dim, n_heads, inner_size=8, n_layers=1),
        torch.nn.Linear(dim, dim),
        n_heads=n_heads,
        score_inputs=["x_i", "x_j", "edge_attr"],
        value_inputs=["x_j"],
        **kwargs,
    )


def test_constructor():

    mlp_attention()

    # Should fail if n_heads is not a positive integer
    with pytest.raises(AssertionError):
        GraphAttention(torch.nn.Identity(), torch.nn.Identity(), n_heads=0)

    # Should fail if the input names are not strings
    with pytest.raises(ValueError):
        GraphAttention(
            torch.nn.Identity(), torch.nn.Identity(), score_inputs=[1]
        )


@pytest.mark.parametrize("leading", [(), (3,)])
def test_forward(leading):

    attention = mlp_attention()
    x = torch.rand(*leading, n_nodes, dim)
    out = attention(edge_index, edge_attr=edge_attr, x=x)
    assert out.shape == x.shape

    # Edge features with the leading dimensions too
    e = edge_attr.expand(*leading, -1, -1)
    assert attention(edge_index, edge_attr=e, x=x).shape == x.shape


def test_inputs_by_name():

    # A score taking the pair tensors by name (score_inputs=None)
    attention = GraphAttention(
        DotProductScore(dim, dim, dim, n_heads=n_heads, edge_dim=edge_dim),
        torch.nn.Linear(dim, dim),
        n_heads=n_heads,
        value_inputs=["x_j"],
    )
    x = torch.rand(n_nodes, dim)
    assert attention(edge_index, edge_attr=edge_attr, x=x).shape == x.shape

    # Several node tensors: score from c, value from x
    c = torch.rand(n_nodes, 4)
    attention = GraphAttention(
        torch.nn.Linear(2 * 4, n_heads),
        torch.nn.Linear(dim, dim),
        n_heads=n_heads,
        score_inputs=["c_i", "c_j"],
        value_inputs=["x_j"],
    )
    assert attention(edge_index, x=x, c=c).shape == x.shape


@pytest.mark.parametrize(
    "normalization, expected",
    [
        # value = 1: the output is the sum of the weights of each receiver
        (None, lambda s, deg: torch.ones_like(deg)),
        (gated_sum, lambda s, deg: torch.sigmoid(s) * deg),
        (gated_mean, lambda s, deg: torch.sigmoid(s) * (deg > 0)),
    ],
)
def test_normalization(normalization, expected):

    # Constant score s: every weight is the same function of s
    s = torch.tensor(0.3)
    kwargs = {} if normalization is None else {"normalization": normalization}
    attention = GraphAttention(
        lambda x_i, **_: s.expand(*x_i.shape[:-1], 1),
        torch.nn.Identity(),
        value_inputs=["x_j"],
        **kwargs,
    )
    out = attention(edge_index, x=torch.ones(n_nodes, 1))[:, 0]
    deg = torch.bincount(edge_index[1], minlength=n_nodes).float()
    has_neighbours = deg > 0
    assert torch.allclose(
        out[has_neighbours], expected(s, deg)[has_neighbours], atol=1e-6
    )

    # Nodes without incoming edges receive zero
    assert torch.all(out[~has_neighbours] == 0)


def test_backward():

    attention = mlp_attention()
    x = torch.rand(n_nodes, dim, requires_grad=True)
    attention(edge_index, edge_attr=edge_attr, x=x).sum().backward()
    assert x.grad is not None
    for parameter in attention.parameters():
        assert parameter.grad is not None
