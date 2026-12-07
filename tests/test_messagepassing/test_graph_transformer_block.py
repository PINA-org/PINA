import pytest
import torch
from pina.model.block.message_passing import GraphTransformerBlock

# Data for testing
hidden_dim = 8
n_heads = 2
n_nodes, n_edges = 10, 20
x = torch.rand(n_nodes, hidden_dim)
edge_index = torch.randint(0, n_nodes, (2, n_edges))

# Variants: (edge_dim, update_edges)
variants = [(None, False), (hidden_dim, False), (hidden_dim, True), (3, True)]


@pytest.mark.parametrize("hidden_dim", [4, 8])
@pytest.mark.parametrize("n_heads", [1, 2, 4])
@pytest.mark.parametrize("edge_dim, update_edges", variants)
def test_constructor(hidden_dim, n_heads, edge_dim, update_edges):

    GraphTransformerBlock(
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        edge_dim=edge_dim,
        update_edges=update_edges,
    )

    # Should fail if hidden_dim is not a positive integer
    with pytest.raises(AssertionError):
        GraphTransformerBlock(hidden_dim=-1)

    # Should fail if n_heads is not a positive integer
    with pytest.raises(AssertionError):
        GraphTransformerBlock(n_heads=0)

    # Should fail if edge_dim is not a positive integer
    with pytest.raises(AssertionError):
        GraphTransformerBlock(edge_dim=-1)

    # Should fail if n_heads does not divide hidden_dim
    with pytest.raises(ValueError):
        GraphTransformerBlock(hidden_dim=6, n_heads=4)

    # Should fail if the edges are updated without edge features
    with pytest.raises(ValueError):
        GraphTransformerBlock(edge_dim=None, update_edges=True)


@pytest.mark.parametrize("leading", [(), (3,)])
@pytest.mark.parametrize("edge_leading", [False, True])
@pytest.mark.parametrize("edge_dim, update_edges", variants)
def test_forward(leading, edge_leading, edge_dim, update_edges):

    block = GraphTransformerBlock(
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        edge_dim=edge_dim,
        update_edges=update_edges,
    )
    x_ = torch.rand(*leading, n_nodes, hidden_dim)
    e_shape = (*leading, n_edges) if edge_leading else (n_edges,)
    e_ = torch.rand(*e_shape, edge_dim) if edge_dim is not None else None
    out_x, out_e = block(x_, edge_index, e_)

    assert out_x.shape == x_.shape
    if update_edges:
        # Edges shared across the leading dimensions are expanded
        assert out_e.shape == (*leading, n_edges, edge_dim)
    else:
        assert out_e is e_


def test_missing_edges():

    # Should fail if the block uses the edges and none are given
    block = GraphTransformerBlock(hidden_dim=hidden_dim, edge_dim=hidden_dim)
    with pytest.raises(ValueError):
        block(x, edge_index)


@pytest.mark.parametrize("edge_dim, update_edges", variants)
def test_leading_slices(edge_dim, update_edges):

    # Each slice of the leading dimensions must equal the slice alone
    block = GraphTransformerBlock(
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        edge_dim=edge_dim,
        update_edges=update_edges,
    )
    x_ = torch.rand(3, n_nodes, hidden_dim)
    e_ = torch.rand(n_edges, edge_dim) if edge_dim is not None else None
    out_x, out_e = block(x_, edge_index, e_)
    out_x1, out_e1 = block(x_[1], edge_index, e_)

    assert torch.allclose(out_x[1], out_x1, atol=1e-6)
    if update_edges:
        assert torch.allclose(out_e[1], out_e1, atol=1e-6)


@pytest.mark.parametrize("edge_dim", [None, hidden_dim])
def test_attention_weights_sum_to_one(edge_dim):

    # With the same value on every sender, the weighted sum of the values
    # received by a node equals that value only if the weights sum to one.
    # Node 4 receives no edge, so it aggregates zero.
    block = GraphTransformerBlock(
        hidden_dim=hidden_dim, n_heads=n_heads, edge_dim=edge_dim
    )
    x_ = torch.rand(5, hidden_dim)
    ei = torch.tensor([[0, 1, 2, 3, 0], [1, 1, 3, 2, 2]])
    e_ = torch.rand(5, edge_dim) if edge_dim is not None else None
    edge = block.e(e_) if edge_dim is not None else None
    score = block.edge_updater(ei, q=block.q(x_), k=block.k(x_), edge=edge)
    value = torch.rand(hidden_dim).expand(5, hidden_dim)
    attn = block.propagate(ei, v=value, score=score, size=(5, 5))

    for node in (1, 2, 3):
        assert torch.allclose(attn[node], value[0], atol=1e-6)
    for node in (0, 4):
        assert torch.allclose(attn[node], torch.zeros(hidden_dim))


def test_isolated_node():

    # A node without incoming edges is only normalized and passed through
    # the feed-forward network
    block = GraphTransformerBlock(hidden_dim=hidden_dim, n_heads=n_heads)
    x_ = torch.rand(5, hidden_dim)
    ei = torch.tensor([[0, 1, 2], [1, 2, 3]])
    out_x, _ = block(x_, ei)

    h = block.node_norm_attn(x_[4] + block.o_h(torch.zeros(hidden_dim)))
    expected = block.node_norm_ffn(h + block.node_ffn(h))
    assert torch.allclose(out_x[4], expected, atol=1e-6)


def test_edges_change_the_output():

    # The edge features modulate the attention if edge_dim is given, and
    # are ignored otherwise
    e1, e2 = torch.rand(n_edges, hidden_dim), torch.rand(n_edges, hidden_dim)

    block = GraphTransformerBlock(
        hidden_dim=hidden_dim, n_heads=n_heads, edge_dim=hidden_dim
    )
    assert not torch.allclose(
        block(x, edge_index, e1)[0], block(x, edge_index, e2)[0]
    )

    block = GraphTransformerBlock(hidden_dim=hidden_dim, n_heads=n_heads)
    assert torch.allclose(
        block(x, edge_index, e1)[0], block(x, edge_index, e2)[0]
    )


@pytest.mark.parametrize("edge_dim, update_edges", variants)
def test_backward(edge_dim, update_edges):

    block = GraphTransformerBlock(
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        edge_dim=edge_dim,
        update_edges=update_edges,
    )
    x_ = x.clone().requires_grad_()
    e_ = (
        torch.rand(n_edges, edge_dim).requires_grad_()
        if edge_dim is not None
        else None
    )
    out_x, out_e = block(x_, edge_index, e_)
    loss = out_x.mean() + (out_e.mean() if update_edges else 0)
    loss.backward()

    assert x_.grad.shape == x_.shape
    if edge_dim is not None:
        assert e_.grad.shape == e_.shape
