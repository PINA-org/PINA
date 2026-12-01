"""Module for the MeshGraphNet block."""

import torch
from torch_geometric.nn import MessagePassing
from pina._src.core.utils import check_positive_integer
from pina._src.model.feed_forward import FeedForward


def _build_mlp(
    input_dim, output_dim, hidden_dim, n_layers, activation, layer_norm
):
    """
    Build the multi-layer perceptron used by the MeshGraphNet components.

    :param int input_dim: The input dimension.
    :param int output_dim: The output dimension.
    :param int hidden_dim: The dimension of the hidden layers.
    :param int n_layers: The number of hidden layers.
    :param torch.nn.Module activation: The activation function.
    :param bool layer_norm: If ``True``, a layer normalization is applied to
        the output.
    :return: The multi-layer perceptron.
    :rtype: torch.nn.Module
    """
    mlp = FeedForward(
        input_dimensions=input_dim,
        output_dimensions=output_dim,
        inner_size=hidden_dim,
        n_layers=n_layers,
        func=activation,
    )
    if layer_norm:
        return torch.nn.Sequential(mlp, torch.nn.LayerNorm(output_dim))
    return mlp


class MeshGraphNetBlock(MessagePassing):
    r"""
    Implementation of the MeshGraphNet block.

    This block performs one message-passing step of the processor proposed by
    Pfaff et al. in 2021. Unlike the
    :class:`~pina.model.block.message_passing.InteractionNetworkBlock`, the
    edges hold a latent state that is updated and returned, so that it can be
    passed to the next block.

    The edge latents are updated first, from the sender and receiver node
    latents and the current edge latent:

    .. math::
        \mathbf{e}_{ij}' = f^E(\mathbf{v}_j, \mathbf{v}_i, \mathbf{e}_{ij}).

    The updated edge latents are then aggregated on the receiver nodes and
    used to update the node latents:

    .. math::
        \mathbf{v}_i' = f^V\left(\mathbf{v}_i, \sum_j \mathbf{e}_{ij}'\right).

    The sum over :math:`j` corresponds to the ``"add"`` aggregation, and the
    message passed to the receiver node is the updated edge latent
    :math:`\mathbf{e}_{ij}'`. Both updates use residual connections, and
    :math:`f^E`, :math:`f^V` are multi-layer perceptrons followed by a layer
    normalization.

    .. seealso::

        **Original reference**: Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A.,
        Battaglia, P. W. (2021).
        *Learning Mesh-Based Simulation with Graph Networks*.
        In International Conference on Learning Representations (ICLR 2021).
        DOI: `<https://doi.org/10.48550/arXiv.2010.03409>`_.

    :Example:

        >>> import torch
        >>> from pina.model.block.message_passing import MeshGraphNetBlock
        >>> block = MeshGraphNetBlock(hidden_dim=16)
        >>> x = torch.randn(10, 16)
        >>> edge_index = torch.randint(0, 10, (2, 30))
        >>> edge_attr = torch.randn(30, 16)
        >>> x, edge_attr = block(x, edge_index, edge_attr)
    """

    def __init__(
        self,
        hidden_dim=128,
        n_layers=2,
        activation=torch.nn.ReLU,
        aggr="add",
        node_dim=-2,
        flow="source_to_target",
    ):
        """
        Initialization of the :class:`MeshGraphNetBlock` class.

        :param int hidden_dim: The dimension of the node and edge latents, and
            of the hidden layers of the multi-layer perceptrons.
            Default is 128.
        :param int n_layers: The number of hidden layers of the multi-layer
            perceptrons. Default is 2.
        :param torch.nn.Module activation: The activation function.
            Default is :class:`torch.nn.ReLU`.
        :param str aggr: The aggregation scheme to use for message passing.
            Available options are "add", "mean", "min", "max", "mul".
            See :class:`torch_geometric.nn.MessagePassing` for more details.
            Default is "add", which sums the updated edge latents on the
            receiver nodes, as the ``unsorted_segment_sum`` of the original
            implementation.
        :param int node_dim: The axis along which to propagate. Default is -2.
        :param str flow: The direction of message passing. Available options
            are "source_to_target" and "target_to_source". See
            :class:`torch_geometric.nn.MessagePassing` for more details.
            Default is "source_to_target".
        :raises AssertionError: If ``hidden_dim`` is not a positive integer.
        :raises AssertionError: If ``n_layers`` is not a positive integer.
        """
        super().__init__(aggr=aggr, node_dim=node_dim, flow=flow)

        # Check values
        check_positive_integer(hidden_dim, strict=True)
        check_positive_integer(n_layers, strict=True)

        # Edge network: [sender, receiver, edge] -> edge
        self.edge_net = _build_mlp(
            input_dim=3 * hidden_dim,
            output_dim=hidden_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            activation=activation,
            layer_norm=True,
        )

        # Node network: [node, aggregated edges] -> node
        self.node_net = _build_mlp(
            input_dim=2 * hidden_dim,
            output_dim=hidden_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            activation=activation,
            layer_norm=True,
        )

    def forward(self, x, edge_index, edge_attr):
        """
        Forward pass of the block.

        :param torch.Tensor x: The node latents, with shape
            ``[*, n_nodes, hidden_dim]``.
        :param torch.Tensor edge_index: The edge indices.
        :param torch.Tensor edge_attr: The edge latents, with shape
            ``[*, n_edges, hidden_dim]``.
        :return: The updated node and edge latents.
        :rtype: tuple[torch.Tensor, torch.Tensor]
        """
        # Update the edges from the current node latents. This must happen
        # before the propagation, since the message is the updated edge latent
        new_edge_attr = self.edge_updater(edge_index, x=x, edge_attr=edge_attr)

        # Aggregate the updated edges and update the nodes. The size is given
        # explicitly, since the message does not use the node features
        n_nodes = x.size(self.node_dim)
        new_x = self.propagate(
            edge_index,
            x=x,
            edge_attr=new_edge_attr,
            size=(n_nodes, n_nodes),
        )

        # Residual connections
        return x + new_x, edge_attr + new_edge_attr

    def edge_update(self, x_i, x_j, edge_attr):
        """
        Compute the updated edge latents.

        :param torch.Tensor x_i: The node latents of the receiver nodes.
        :param torch.Tensor x_j: The node latents of the sender nodes.
        :param torch.Tensor edge_attr: The edge latents.
        :return: The updated edge latents, without residual connection.
        :rtype: torch.Tensor
        """
        return self.edge_net(torch.cat((x_j, x_i, edge_attr), dim=-1))

    def message(self, edge_attr):
        r"""
        Compute the message to be passed between nodes.

        The message is the edge latent itself, with no further transformation.
        The edge latent must already be updated by :meth:`edge_update`, which
        is called in :meth:`forward` before the propagation: the message is
        then the updated edge latent :math:`\mathbf{e}_{ij}'`, without
        residual connection.

        :param torch.Tensor edge_attr: The updated edge latents.
        :return: The message to be passed.
        :rtype: torch.Tensor
        """
        return edge_attr

    def update(self, message, x):
        """
        Update the node latents with the aggregated messages.

        :param torch.Tensor message: The aggregated messages.
        :param torch.Tensor x: The node latents.
        :return: The updated node latents, without residual connection.
        :rtype: torch.Tensor
        """
        return self.node_net(torch.cat((x, message), dim=-1))
