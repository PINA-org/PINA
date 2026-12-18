"""Module for the graph attention block."""

from torch_geometric.utils import scatter, softmax
from pina._src.model.block.attention.base_attention import BaseAttention


class GraphAttention(BaseAttention):
    r"""
    Attention of each node on its neighbours in a graph.

    Each receiver :math:`i` attends only to its senders :math:`j`, given by
    ``edge_index``:

    .. math::
        \mathbf{y}_i = \sum_{j \in \mathcal{N}(i)} w_{ij} \, v(i, j), \qquad
        w_{ij} = \underset{j \in \mathcal{N}(i)}{\mathrm{softmax}}
        \big(s(i, j)\big).

    The node tensors have shape ``[*, N, F]`` and the edge features
    ``[E, F_e]`` or ``[*, E, F_e]``; the leading dimensions are independent.
    The graph does not need to be a mesh: any restriction of the pairs, e.g.
    the k nearest neighbours or only the past time steps, is expressed by
    ``edge_index``. Nodes without incoming edges receive zero.

    The softmax can be replaced by another ``normalization``, e.g.
    :func:`~pina.model.block.attention.gated_sum`, which keeps the number of
    neighbours as a sum aggregation does.

    .. seealso::

        **Original reference**: Dwivedi, V. P., Bresson, X. (2021).
        *A Generalization of Transformer Networks to Graphs*.
        AAAI Workshop on Deep Learning on Graphs.
        DOI: `<https://doi.org/10.48550/arXiv.2012.09699>`_.

    :Example:

        >>> import torch
        >>> from pina.model import FeedForward
        >>> from pina.model.block.attention import GraphAttention
        >>> attention = GraphAttention(
        ...     FeedForward(2 * 16 + 4, 4, inner_size=16, n_layers=1),
        ...     torch.nn.Linear(16, 16),
        ...     n_heads=4,
        ...     score_inputs=["x_i", "x_j", "edge_attr"],
        ...     value_inputs=["x_j"],
        ... )
        >>> x = torch.randn(10, 16)
        >>> edge_index = torch.randint(0, 10, (2, 30))
        >>> edge_attr = torch.randn(30, 4)
        >>> y = attention(edge_index, edge_attr=edge_attr, x=x)
    """

    def __init__(
        self,
        score,
        value,
        n_heads=1,
        score_inputs=None,
        value_inputs=None,
        normalization=softmax,
    ):
        """
        Initialization of the :class:`GraphAttention` class.

        :param torch.nn.Module score: The score module, returning one score
            per head.
        :param value: The value module, or any callable taking the pair
            tensors by name.
        :type value: torch.nn.Module | Callable
        :param int n_heads: The number of heads. Default is 1.
        :param list[str] score_inputs: The names of the pair tensors
            concatenated and passed to ``score``. If ``None``, ``score``
            receives all the pair tensors by name. Default is ``None``.
        :param list[str] value_inputs: The names of the pair tensors
            concatenated and passed to ``value``. If ``None``, ``value``
            receives all the pair tensors by name. Default is ``None``.
        :param Callable normalization: The function
            ``(score, index, num_nodes, dim) -> weight`` turning the scores
            into the weights of the senders of each receiver, ``index`` being
            the receiver of each edge. Default is
            :func:`torch_geometric.utils.softmax`.
        :raises AssertionError: If ``n_heads`` is not a positive integer.
        :raises ValueError: If ``score_inputs`` or ``value_inputs`` is not a
            list of strings.
        """
        super().__init__(score, value, n_heads, score_inputs, value_inputs)
        self.normalization = normalization

    def forward(self, edge_index, edge_attr=None, **nodes):
        """
        Forward pass of the block.

        :param torch.Tensor edge_index: The edges, with shape ``[2, E]``,
            from the senders (first row) to the receivers (second row).
        :param torch.Tensor edge_attr: The edge features, with shape
            ``[E, F_e]`` or ``[*, E, F_e]``. Default is ``None``.
        :param dict nodes: The node tensors, by name, each with shape
            ``[*, N, F]``.
        :return: The weighted sum of the values, with shape ``[*, N, dim]``.
        :rtype: torch.Tensor
        """
        src, dst = edge_index
        n_nodes = next(iter(nodes.values())).shape[-2]

        # For each tensor, its receiver (_i) and sender (_j) on each edge
        pairs = {"edge_attr": edge_attr}
        for name, t in nodes.items():
            pairs[f"{name}_i"] = t[..., dst, :]
            pairs[f"{name}_j"] = t[..., src, :]

        # Scores [*, E, n_heads], weights of the senders of each receiver
        score = self.compute_score(pairs)
        weight = self.normalization(score, dst, num_nodes=n_nodes, dim=-2)

        # Values on the edges, split into heads: [*, E, n_heads, head_dim]
        value = self.compute_value(pairs)
        value = value.reshape(value.shape[:-1] + (self.n_heads, -1))

        message = weight.unsqueeze(-1) * value
        out = scatter(message, dst, dim=-3, dim_size=n_nodes, reduce="sum")
        return out.flatten(start_dim=-2)
