"""Module for the MeshGraphNet model class."""

import copy
from pina._src.model.feed_forward import FeedForward
import torch
from torch_geometric.nn.aggr import Aggregation
from pina._src.core.utils import check_positive_integer
from pina._src.model.block.message_passing.mesh_graph_net_block import (
    MeshGraphNetBlock,
)


class MeshGraphNet(torch.nn.Module):
    r"""
    Implementation of the MeshGraphNet model.

    MeshGraphNet is an encode-process-decode graph neural network for
    mesh-based simulations, proposed by Pfaff et al. in 2021:

    * **Encoder**: two multi-layer perceptrons map the node and edge features
      to latents of dimension ``hidden_dim``.
    * **Processor**: ``n_message_passing_steps`` blocks of
      :class:`~pina.model.block.message_passing.MeshGraphNetBlock`, each with
      its own parameters, update the node and edge latents.
    * **Decoder**: a multi-layer perceptron maps the node latents to the
      output.

    The model does not build any physical feature: node and edge features
    (e.g. relative positions and their norms) must be computed beforehand and
    stored in ``graph.x`` and ``graph.edge_attr``. The output is typically
    interpreted as a derivative of the state, to be integrated outside the
    model.

    The node features may have extra leading dimensions, such as the windows
    of a time series, with shape ``[*, n_nodes, node_feature_dim]``. If the
    edge features have shape ``[n_edges, edge_feature_dim]``, they are shared
    across the leading dimensions.

    .. seealso::

        **Original reference**: Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A.,
        Battaglia, P. W. (2021).
        *Learning Mesh-Based Simulation with Graph Networks*.
        In International Conference on Learning Representations (ICLR 2021).
        DOI: `<https://doi.org/10.48550/arXiv.2010.03409>`_.

    :Example:

        >>> import torch
        >>> from pina.graph import Graph
        >>> from pina.model import MeshGraphNet
        >>> graph = Graph(
        ...     x=torch.randn(10, 4),
        ...     edge_index=torch.randint(0, 10, (2, 30)),
        ...     edge_attr=torch.randn(30, 3),
        ... )
        >>> model = MeshGraphNet(
        ...     node_feature_dim=4, edge_feature_dim=3, output_dim=2
        ... )
        >>> output = model(graph)
    """

    def __init__(
        self,
        node_feature_dim,
        edge_feature_dim,
        output_dim,
        hidden_dim=128,
        n_layers=2,
        n_message_passing_steps=15,
        activation=torch.nn.ReLU,
        aggr="add",
    ):
        """
        Initialization of the :class:`MeshGraphNet` class.

        :param int node_feature_dim: The dimension of the node features.
        :param int edge_feature_dim: The dimension of the edge features.
        :param int output_dim: The dimension of the output of each node.
        :param int hidden_dim: The dimension of the node and edge latents, and
            of the hidden layers of the multi-layer perceptrons.
            Default is 128.
        :param int n_layers: The number of hidden layers of each multi-layer
            perceptron. Default is 2.
        :param int n_message_passing_steps: The number of message-passing
            blocks, i.e. the number of hops each node can see. Default is 15.
        :param torch.nn.Module activation: The activation function.
            Default is :class:`torch.nn.ReLU`.
        :param aggr: The aggregation scheme to use for message passing: a
            string, e.g. "add" or "mean", or an aggregation module, e.g.
            :class:`torch_geometric.nn.aggr.AttentionalAggregation`, copied
            in each block so that its parameters are not shared.
            See :class:`torch_geometric.nn.MessagePassing` for more details.
            Default is "add", which sums the updated edge latents on the
            receiver nodes, as in the original implementation.
        :type aggr: str | torch_geometric.nn.aggr.Aggregation
        :raises AssertionError: If ``node_feature_dim`` is not a positive
            integer.
        :raises AssertionError: If ``edge_feature_dim`` is not a positive
            integer.
        :raises AssertionError: If ``output_dim`` is not a positive integer.
        :raises AssertionError: If ``hidden_dim`` is not a positive integer.
        :raises AssertionError: If ``n_layers`` is not a positive integer.
        :raises AssertionError: If ``n_message_passing_steps`` is not a
            positive integer.
        """
        super().__init__()

        # Check values
        check_positive_integer(node_feature_dim, strict=True)
        check_positive_integer(edge_feature_dim, strict=True)
        check_positive_integer(output_dim, strict=True)
        check_positive_integer(hidden_dim, strict=True)
        check_positive_integer(n_layers, strict=True)
        check_positive_integer(n_message_passing_steps, strict=True)

        # Encoder
        self.node_encoder = FeedForward(
            input_dimensions=node_feature_dim,
            output_dimensions=hidden_dim,
            inner_size=hidden_dim,
            n_layers=n_layers,
            func=activation,
        )
        self.node_norm = torch.nn.LayerNorm(hidden_dim)

        self.edge_encoder = FeedForward(
            input_dimensions=edge_feature_dim,
            output_dimensions=hidden_dim,
            inner_size=hidden_dim,
            n_layers=n_layers,
            func=activation,
        )
        self.edge_norm = torch.nn.LayerNorm(hidden_dim)

        # Processor: one block per step, parameters are not shared (an
        # aggregation module is copied in each block)
        self.blocks = torch.nn.ModuleList(
            [
                MeshGraphNetBlock(
                    aggr=(
                        copy.deepcopy(aggr)
                        if isinstance(aggr, Aggregation)
                        else aggr
                    ),
                    hidden_dim=hidden_dim,
                    n_layers=n_layers,
                    activation=activation,
                )
                for _ in range(n_message_passing_steps)
            ]
        )

        # Decoder: no layer normalization, the output is unbounded
        self.decoder = FeedForward(
            input_dimensions=hidden_dim,
            output_dimensions=output_dim,
            inner_size=hidden_dim,
            n_layers=n_layers,
            func=activation,
        )

    def forward(self, graph):
        """
        Forward pass of the model.

        :param graph: The input graph, with node features ``x`` of shape
            ``[*, n_nodes, node_feature_dim]``, edge features ``edge_attr`` of
            shape ``[n_edges, edge_feature_dim]`` or
            ``[*, n_edges, edge_feature_dim]``, and ``edge_index``.
        :type graph: Graph | Data
        :raises ValueError: If the graph has no edge features.
        :return: The output of each node, with shape
            ``[*, n_nodes, output_dim]``.
        :rtype: torch.Tensor
        """
        if graph.edge_attr is None:
            raise ValueError("MeshGraphNet requires the edge features.")

        x = graph.x.as_subclass(torch.Tensor)
        edge_attr = graph.edge_attr.as_subclass(torch.Tensor)

        # Encode
        x = self.node_encoder(x)
        x = self.node_norm(x)
        edge_attr = self.edge_encoder(edge_attr)
        edge_attr = self.edge_norm(edge_attr)

        # Share the edge latents across the leading dimensions of the nodes
        if edge_attr.dim() < x.dim():
            edge_attr = edge_attr.expand(*x.shape[:-2], -1, -1)

        # Process
        for block in self.blocks:
            x, edge_attr = block(x, graph.edge_index, edge_attr)

        # Decode
        return self.decoder(x)
