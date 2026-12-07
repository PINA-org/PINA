"""Module for the Graph Transformer block."""

import math
import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from pina._src.core.utils import check_consistency, check_positive_integer
from pina._src.model.feed_forward import FeedForward


class GraphTransformerBlock(MessagePassing):
    r"""
    Implementation of the Graph Transformer block.

    This block performs one layer of the Graph Transformer proposed by
    Dwivedi and Bresson in 2021: a multi-head attention restricted to the
    neighbours of each node, followed by a feed-forward network, both with
    residual connections and normalization.

    For each head, the attention score of the edge from node :math:`j` to
    node :math:`i` is computed channel by channel, and modulated by the edge
    features when they are given:

    .. math::
        \hat{\mathbf{s}}_{ij} = \frac{Q \mathbf{h}_i \odot K \mathbf{h}_j}
        {\sqrt{d_k}} \odot E \mathbf{e}_{ij},

    where :math:`d_k` is the dimension of each head. The attention weights
    are obtained by summing the score over the channels of each head and
    normalizing it over the neighbours of node :math:`i`:

    .. math::
        w_{ij} = \mathrm{softmax}_{j \in \mathcal{N}(i)}
        \left( \sum_c \hat{s}_{ij,c} \right).

    The node latents are then updated as:

    .. math::
        \mathbf{h}_i \leftarrow \mathrm{Norm}\left(\mathbf{h}_i +
        O_h \sum_{j \in \mathcal{N}(i)} w_{ij} V \mathbf{h}_j\right),
        \qquad
        \mathbf{h}_i \leftarrow \mathrm{Norm}\left(\mathbf{h}_i +
        \mathrm{FFN}_h(\mathbf{h}_i)\right).

    If ``update_edges`` is ``True``, the edge latents are updated from the
    scores, before the softmax:

    .. math::
        \mathbf{e}_{ij} \leftarrow \mathrm{Norm}\left(\mathbf{e}_{ij} +
        O_e \hat{\mathbf{s}}_{ij}\right),
        \qquad
        \mathbf{e}_{ij} \leftarrow \mathrm{Norm}\left(\mathbf{e}_{ij} +
        \mathrm{FFN}_e(\mathbf{e}_{ij})\right).

    Unlike the original implementation, the normalization is a layer
    normalization instead of a batch normalization, so that the output of a
    graph does not depend on the other graphs of the batch.

    The node latents must have the node dimension second to last, with
    shape ``[*, n_nodes, hidden_dim]``, where the extra leading dimensions
    may be, for instance, the windows of a time series. The edge features
    may have shape ``[n_edges, edge_dim]``, shared across the leading
    dimensions, or ``[*, n_edges, edge_dim]``. Tensors with a different
    layout, such as ``[n_nodes, *, hidden_dim]``, must be permuted before
    calling the block.

    .. seealso::

        **Original reference**: Dwivedi, V. P., Bresson, X. (2021).
        *A Generalization of Transformer Networks to Graphs*.
        In AAAI 2021 Workshop on Deep Learning on Graphs: Methods and
        Applications (DLG-AAAI 2021).
        DOI: `<https://doi.org/10.48550/arXiv.2012.09699>`_.

    :Example:

        >>> import torch
        >>> from pina.model.block.message_passing import GraphTransformerBlock
        >>> block = GraphTransformerBlock(
        ...     hidden_dim=16, n_heads=4, edge_dim=16, update_edges=True
        ... )
        >>> x = torch.randn(10, 16)
        >>> edge_index = torch.randint(0, 10, (2, 30))
        >>> edge_attr = torch.randn(30, 16)
        >>> x, edge_attr = block(x, edge_index, edge_attr)
    """

    def __init__(
        self,
        hidden_dim=128,
        n_heads=4,
        edge_dim=None,
        update_edges=False,
        activation=torch.nn.ReLU,
        clamp=5.0,
        flow="source_to_target",
    ):
        """
        Initialization of the :class:`GraphTransformerBlock` class.

        :param int hidden_dim: The dimension of the node latents.
            Default is 128.
        :param int n_heads: The number of attention heads. It must divide
            ``hidden_dim``. Default is 4.
        :param int edge_dim: The dimension of the edge features. If ``None``,
            the edge features are not used and are returned unchanged.
            Default is ``None``.
        :param bool update_edges: If ``True``, the edge features are updated
            from the attention scores and returned. It requires ``edge_dim``.
            Default is ``False``.
        :param torch.nn.Module activation: The activation function of the
            feed-forward networks. Default is :class:`torch.nn.ReLU`.
        :param float clamp: The attention scores are clamped to
            ``[-clamp, clamp]`` before the softmax, for numerical stability,
            as in the original implementation. Default is 5.0.
        :param str flow: The direction of message passing. Available options
            are "source_to_target" and "target_to_source". See
            :class:`torch_geometric.nn.MessagePassing` for more details.
            Default is "source_to_target".

        :raises AssertionError: If ``hidden_dim`` is not a positive integer.
        :raises AssertionError: If ``n_heads`` is not a positive integer.
        :raises AssertionError: If ``edge_dim`` is neither ``None`` nor a
            positive integer.
        :raises ValueError: If ``n_heads`` does not divide ``hidden_dim``.
        :raises ValueError: If ``update_edges`` is ``True`` and ``edge_dim``
            is ``None``.
        """
        # The nodes are on the second to last dimension: [*, n_nodes, hidden]
        super().__init__(aggr="add", node_dim=-2, flow=flow)

        # Check values
        check_positive_integer(hidden_dim, strict=True)
        check_positive_integer(n_heads, strict=True)
        check_consistency(update_edges, bool)
        check_consistency(clamp, (float, int))
        if edge_dim is not None:
            check_positive_integer(edge_dim, strict=True)
        if hidden_dim % n_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must divide hidden_dim ({hidden_dim})."
            )
        if update_edges and edge_dim is None:
            raise ValueError("update_edges=True requires edge_dim.")

        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.update_edges = update_edges
        self.clamp = clamp

        # Attention: queries, keys and values from the nodes
        self.q = torch.nn.Linear(hidden_dim, hidden_dim)
        self.k = torch.nn.Linear(hidden_dim, hidden_dim)
        self.v = torch.nn.Linear(hidden_dim, hidden_dim)
        self.o_h = torch.nn.Linear(hidden_dim, hidden_dim)

        # Projection of the edge features modulating the scores
        self.e = (
            torch.nn.Linear(edge_dim, hidden_dim)
            if edge_dim is not None
            else None
        )

        # Node update: residual and normalization, then feed-forward network
        self.node_norm_attn = torch.nn.LayerNorm(hidden_dim)
        self.node_ffn = FeedForward(
            input_dimensions=hidden_dim,
            output_dimensions=hidden_dim,
            inner_size=2 * hidden_dim,
            n_layers=1,
            func=activation,
        )
        self.node_norm_ffn = torch.nn.LayerNorm(hidden_dim)

        # Edge update: the same, from the attention scores
        if update_edges:
            self.o_e = torch.nn.Linear(hidden_dim, edge_dim)
            self.edge_norm_attn = torch.nn.LayerNorm(edge_dim)
            self.edge_ffn = FeedForward(
                input_dimensions=edge_dim,
                output_dimensions=edge_dim,
                inner_size=2 * edge_dim,
                n_layers=1,
                func=activation,
            )
            self.edge_norm_ffn = torch.nn.LayerNorm(edge_dim)

    def forward(self, x, edge_index, edge_attr=None):
        """
        Forward pass of the block.

        :param torch.Tensor x: The node latents, with shape
            ``[*, n_nodes, hidden_dim]``.
        :param torch.Tensor edge_index: The edge indices.
        :param edge_attr: The edge features, with shape
            ``[n_edges, edge_dim]`` or ``[*, n_edges, edge_dim]``. They are
            ignored if ``edge_dim`` is ``None``. Default is ``None``.
        :type edge_attr: torch.Tensor | None
        :raises ValueError: If ``edge_dim`` is given and ``edge_attr`` is
            ``None``.
        :return: The updated node latents and the edge features, updated if
            ``update_edges`` is ``True`` and unchanged otherwise.
        :rtype: tuple[torch.Tensor, torch.Tensor | None]
        """
        if self.e is not None and edge_attr is None:
            raise ValueError("The block requires the edge features.")

        # Attention scores of each edge, all heads together
        edge = self.e(edge_attr) if self.e is not None else None
        score = self.edge_updater(
            edge_index, q=self.q(x), k=self.k(x), edge=edge
        )

        # Aggregate the values of the neighbours, weighted by the attention
        n_nodes = x.size(self.node_dim)
        attn = self.propagate(
            edge_index, v=self.v(x), score=score, size=(n_nodes, n_nodes)
        )

        # Update the nodes
        x = self.node_norm_attn(x + self.o_h(attn))
        x = self.node_norm_ffn(x + self.node_ffn(x))

        # Update the edges from the scores, before the softmax
        if self.update_edges:
            edge_attr = self.edge_norm_attn(edge_attr + self.o_e(score))
            edge_attr = self.edge_norm_ffn(edge_attr + self.edge_ffn(edge_attr))

        return x, edge_attr

    def edge_update(self, q_i, k_j, edge):
        """
        Compute the attention scores of the edges, channel by channel.

        :param torch.Tensor q_i: The queries of the receiver nodes.
        :param torch.Tensor k_j: The keys of the sender nodes.
        :param edge: The projected edge features, or ``None``.
        :type edge: torch.Tensor | None
        :return: The attention scores, with shape ``[*, n_edges, hidden_dim]``.
        :rtype: torch.Tensor
        """
        score = q_i * k_j / math.sqrt(self.head_dim)
        if edge is not None:
            score = score * edge
        return score

    def message(self, v_j, score, index, size_i):
        """
        Compute the values of the senders, weighted by the attention.

        The scores are summed over the channels of each head, clamped, and
        normalized with a softmax over the neighbours of each receiver node.

        :param torch.Tensor v_j: The values of the sender nodes.
        :param torch.Tensor score: The attention scores of the edges.
        :param torch.Tensor index: The receiver node of each edge.
        :param int size_i: The number of receiver nodes.
        :return: The weighted values, with shape ``[*, n_edges, hidden_dim]``.
        :rtype: torch.Tensor
        """
        # Split the channels into heads:
        # [*, n_edges, hidden_dim] -> [*, n_edges, n_heads, head_dim]
        heads = score.shape[:-1] + (self.n_heads, self.head_dim)
        score = score.reshape(heads)
        value = v_j.reshape(heads)

        # One score per head, summing the channels of the head:
        # [*, n_edges, n_heads]
        score = score.sum(dim=-1).clamp(-self.clamp, self.clamp)

        # Attention weights: softmax over the neighbours of each receiver
        # node, separately for each head: [*, n_edges, n_heads]
        weight = softmax(score, index, num_nodes=size_i, dim=-2)

        # Weight the values of each head with the weight of that head:
        # [*, n_edges, n_heads, head_dim]
        message = weight.unsqueeze(-1) * value

        # Merge the heads back: [*, n_edges, hidden_dim]
        return message.flatten(start_dim=-2)
