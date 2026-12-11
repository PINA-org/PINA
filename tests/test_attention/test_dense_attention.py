import pytest
import torch
from pina.model import FeedForward
from pina.model.block.attention import (
    DenseAttention,
    GraphAttention,
    DotProductScore,
)

# Data for testing
n_tokens, dim, n_heads = 7, 8, 2


def dot_product_attention():
    return DenseAttention(
        DotProductScore(dim, dim, dim, n_heads=n_heads),
        torch.nn.Linear(dim, dim),
        n_heads=n_heads,
        value_inputs=["x_j"],
    )


@pytest.mark.parametrize("leading", [(), (3,)])
def test_forward(leading):

    x = torch.rand(*leading, n_tokens, dim)
    assert dot_product_attention()(x=x).shape == x.shape


def test_scaled_dot_product_attention():

    # Same result as PyTorch's scaled_dot_product_attention
    attention = dot_product_attention()
    x = torch.rand(3, n_tokens, dim)
    score = attention.score

    def heads(t):
        return t.reshape(3, n_tokens, n_heads, -1).transpose(1, 2)

    expected = torch.nn.functional.scaled_dot_product_attention(
        heads(score.q(x)), heads(score.k(x)), heads(attention.value(x))
    )
    expected = expected.transpose(1, 2).flatten(start_dim=-2)
    assert torch.allclose(attention(x=x), expected, atol=1e-6)


def test_constant_score_is_mean():

    # A constant score gives weights 1/N: the output is the mean of the values
    attention = DenseAttention(
        lambda x_i, x_j, **_: torch.zeros(
            torch.broadcast_shapes(x_i.shape[:-1], x_j.shape[:-1]) + (1,)
        ),
        torch.nn.Identity(),
        value_inputs=["x_j"],
    )
    x = torch.rand(3, n_tokens, dim)
    expected = x.mean(dim=-2, keepdim=True).expand_as(x)
    assert torch.allclose(attention(x=x), expected, atol=1e-6)


def test_same_as_graph_on_complete_graph():

    # The dense attention is the graph attention on the complete graph
    def make(cls):
        torch.manual_seed(0)
        return cls(
            FeedForward(2 * dim, n_heads, inner_size=8, n_layers=1),
            torch.nn.Linear(dim, dim),
            n_heads=n_heads,
            score_inputs=["x_i", "x_j"],
            value_inputs=["x_j"],
        )

    receiver, sender = torch.meshgrid(
        torch.arange(n_tokens), torch.arange(n_tokens), indexing="ij"
    )
    edge_index = torch.stack([sender.flatten(), receiver.flatten()])
    x = torch.rand(3, n_tokens, dim)
    dense = make(DenseAttention)(x=x)
    graph = make(GraphAttention)(edge_index, x=x)
    assert torch.allclose(dense, graph, atol=1e-6)


def test_value_uses_senders_only():

    # The dense value is computed once per sender: x_i is not available
    attention = DenseAttention(
        torch.nn.Linear(2 * dim, n_heads),
        torch.nn.Linear(2 * dim, dim),
        n_heads=n_heads,
        score_inputs=["x_i", "x_j"],
        value_inputs=["x_i", "x_j"],
    )
    with pytest.raises(KeyError):
        attention(x=torch.rand(n_tokens, dim))
