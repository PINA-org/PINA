import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.nn.aggr import AttentionalAggregation
from pina import LabelTensor
from pina.graph import Graph
from pina.model import MeshGraphNet

node_feature_dim, edge_feature_dim, output_dim = 4, 3, 2


def make_graph(leading=(), edge_leading=()):
    # Graph only accepts 2D edge features: use Data for per-window edges
    graph_cls = Data if edge_leading else Graph
    return graph_cls(
        x=torch.rand(*leading, 10, node_feature_dim),
        edge_index=torch.randint(0, 10, (2, 20)),
        edge_attr=torch.rand(*edge_leading, 20, edge_feature_dim),
    )


def make_model(**kwargs):
    return MeshGraphNet(
        node_feature_dim=node_feature_dim,
        edge_feature_dim=edge_feature_dim,
        output_dim=output_dim,
        hidden_dim=8,
        **kwargs,
    )


@pytest.mark.parametrize("n_message_passing_steps", [1, 3])
@pytest.mark.parametrize("n_layers", [1, 2])
def test_constructor(n_message_passing_steps, n_layers):

    model = make_model(
        n_message_passing_steps=n_message_passing_steps, n_layers=n_layers
    )
    assert len(model.blocks) == n_message_passing_steps

    # Should fail if node_feature_dim is negative
    with pytest.raises(AssertionError):
        MeshGraphNet(node_feature_dim=-1, edge_feature_dim=3, output_dim=2)

    # Should fail if edge_feature_dim is negative
    with pytest.raises(AssertionError):
        MeshGraphNet(node_feature_dim=4, edge_feature_dim=-1, output_dim=2)

    # Should fail if output_dim is negative
    with pytest.raises(AssertionError):
        MeshGraphNet(node_feature_dim=4, edge_feature_dim=3, output_dim=-1)

    # Should fail if hidden_dim is negative
    with pytest.raises(AssertionError):
        MeshGraphNet(
            node_feature_dim=4, edge_feature_dim=3, output_dim=2, hidden_dim=-1
        )

    # Should fail if n_layers is negative
    with pytest.raises(AssertionError):
        make_model(n_layers=-1)

    # Should fail if n_message_passing_steps is negative
    with pytest.raises(AssertionError):
        make_model(n_message_passing_steps=-1)


def test_parameters_not_shared():

    model = make_model(n_message_passing_steps=2)
    params_0 = list(model.blocks[0].parameters())
    params_1 = list(model.blocks[1].parameters())
    assert all(p0 is not p1 for p0, p1 in zip(params_0, params_1))
    assert not torch.equal(params_0[0], params_1[0])


@pytest.mark.parametrize(
    "leading, edge_leading", [((), ()), ((3,), ()), ((3,), (3,))]
)
def test_forward(leading, edge_leading):

    model = make_model(n_message_passing_steps=2)
    graph = make_graph(leading, edge_leading)
    output_ = model(graph)
    assert output_.shape == (*leading, 10, output_dim)


def test_forward_label_tensor():

    model = make_model(n_message_passing_steps=2)
    graph = make_graph()
    graph.x = LabelTensor(graph.x, [f"x{i}" for i in range(node_feature_dim)])
    output_ = model(graph)
    assert output_.shape == (10, output_dim)


def test_forward_without_edge_attr():

    model = make_model(n_message_passing_steps=1)
    graph = Graph(
        x=torch.rand(10, node_feature_dim),
        edge_index=torch.randint(0, 10, (2, 20)),
    )
    with pytest.raises(ValueError):
        model(graph)


def test_backward():

    model = make_model(n_message_passing_steps=2)
    graph = make_graph((3,))
    graph.x.requires_grad_()
    output_ = model(graph)
    output_.mean().backward()
    assert graph.x.grad.shape == graph.x.shape


@pytest.mark.parametrize("leading", [(), (3,)])
def test_aggregation_module(leading):

    # An aggregation module (attention on the messages) instead of "add"
    aggr = AttentionalAggregation(gate_nn=torch.nn.Linear(8, 1))
    model = make_model(n_message_passing_steps=3, aggr=aggr)
    output_ = model(make_graph(leading))
    assert output_.shape == (*leading, 10, output_dim)

    # One copy per block: the aggregation parameters are not shared
    modules = [block.aggr_module for block in model.blocks]
    assert len({id(m) for m in modules}) == len(model.blocks)
    assert all(m is not aggr for m in modules)
    gate = [m.gate_nn.weight for m in modules]
    assert len({w.data_ptr() for w in gate}) == len(model.blocks)
