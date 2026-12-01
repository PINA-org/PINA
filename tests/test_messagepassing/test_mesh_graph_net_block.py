import pytest
import torch
from pina.model.block.message_passing import MeshGraphNetBlock

# Data for testing
hidden_dim = 8
x = torch.rand(10, hidden_dim)
edge_index = torch.randint(0, 10, (2, 20))
edge_attr = torch.rand(20, hidden_dim)


@pytest.mark.parametrize("hidden_dim", [4, 8])
@pytest.mark.parametrize("n_layers", [1, 2])
def test_constructor(hidden_dim, n_layers):

    MeshGraphNetBlock(hidden_dim=hidden_dim, n_layers=n_layers)

    # Should fail if hidden_dim is negative
    with pytest.raises(AssertionError):
        MeshGraphNetBlock(hidden_dim=-1)

    # Should fail if n_layers is negative
    with pytest.raises(AssertionError):
        MeshGraphNetBlock(n_layers=-1)


@pytest.mark.parametrize("leading", [(), (3,)])
def test_forward(leading):

    block = MeshGraphNetBlock(hidden_dim=hidden_dim)
    x_ = torch.rand(*leading, 10, hidden_dim)
    e_ = torch.rand(*leading, 20, hidden_dim)
    out_x, out_e = block(x_, edge_index, e_)
    assert out_x.shape == x_.shape
    assert out_e.shape == e_.shape


def test_isolated_nodes():

    # Node 4 receives no edge: it must be kept, with zero aggregated message
    block = MeshGraphNetBlock(hidden_dim=hidden_dim)
    x_ = torch.rand(5, hidden_dim)
    ei = torch.tensor([[0, 1, 2], [1, 2, 3]])
    e_ = torch.rand(3, hidden_dim)
    out_x, _ = block(x_, ei, e_)
    assert out_x.shape == x_.shape
    expected = x_[4] + block.node_net(
        torch.cat((x_[4], torch.zeros(hidden_dim)), dim=-1)
    )
    assert torch.allclose(out_x[4], expected, atol=1e-6)


def test_message_is_updated_edge():

    # The aggregated message must be the updated edge latent, before residual
    block = MeshGraphNetBlock(hidden_dim=hidden_dim)
    x_ = torch.rand(3, hidden_dim)
    ei = torch.tensor([[0, 1], [2, 2]])
    e_ = torch.rand(2, hidden_dim)
    out_x, out_e = block(x_, ei, e_)
    new_e = block.edge_net(torch.cat((x_[ei[0]], x_[ei[1]], e_), dim=-1))
    assert torch.allclose(out_e, e_ + new_e, atol=1e-6)
    expected = x_[2] + block.node_net(torch.cat((x_[2], new_e.sum(0)), dim=-1))
    assert torch.allclose(out_x[2], expected, atol=1e-6)


def test_backward():

    block = MeshGraphNetBlock(hidden_dim=hidden_dim)
    x_ = x.clone().requires_grad_()
    e_ = edge_attr.clone().requires_grad_()
    out_x, out_e = block(x_, edge_index, e_)
    loss = out_x.mean() + out_e.mean()
    loss.backward()
    assert x_.grad.shape == x_.shape
    assert e_.grad.shape == e_.shape
