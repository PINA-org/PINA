"""Module for the score aggregation."""

from torch_geometric.nn.aggr import Aggregation
from torch_geometric.utils import softmax


class ScoreAggregation(Aggregation):
    r"""
    Aggregation of the messages weighted by a learned score.

    The messages :math:`\mathbf{m}_{ij}` sent to each receiver :math:`i` are
    summed with weights computed from the messages themselves:

    .. math::
        \mathbf{y}_i = \sum_{j \in \mathcal{N}(i)} w_{ij} \, v(\mathbf{m}_{ij}),
        \qquad
        w_{ij} = \underset{j \in \mathcal{N}(i)}{\mathrm{softmax}}
        \big(s(\mathbf{m}_{ij})\big).

    It can be passed as ``aggr`` to any
    :class:`torch_geometric.nn.MessagePassing` block, in place of a sum or a
    mean. The score sees only the messages, not the receiver and sender
    features separately: when these are needed, e.g. for a query-key score,
    use :class:`~pina.model.block.attention.GraphAttention`.

    With the softmax and the same modules, it is equivalent to
    :class:`torch_geometric.nn.aggr.AttentionalAggregation`; the softmax can
    be replaced by another ``normalization``, e.g.
    :func:`~pina.model.block.attention.gated_sum`.

    :Example:

        >>> import torch
        >>> from pina.model.block.attention import ScoreAggregation, gated_sum
        >>> aggr = ScoreAggregation(torch.nn.Linear(16, 1), normalization=gated_sum)
        >>> messages = torch.randn(30, 16)
        >>> index = torch.randint(0, 10, (30,))
        >>> y = aggr(messages, index, dim_size=10)
    """

    def __init__(self, score, value=None, normalization=softmax):
        """
        Initialization of the :class:`ScoreAggregation` class.

        :param torch.nn.Module score: The score module, mapping each message
            to one score, or to one score per feature of the value.
        :param torch.nn.Module value: The value module, applied to each
            message. If ``None``, the messages are used as values.
            Default is ``None``.
        :param Callable normalization: The function
            ``(score, index, num_nodes, dim) -> weight`` turning the scores
            into the weights of the senders of each receiver, ``index`` being
            the receiver of each message. Default is
            :func:`torch_geometric.utils.softmax`.
        """
        super().__init__()
        self.score = score
        self.value = value
        self.normalization = normalization

    def forward(self, x, index=None, ptr=None, dim_size=None, dim=-2, **kwargs):
        """
        Forward pass of the aggregation.

        :param torch.Tensor x: The messages, with shape ``[*, E, F]``.
        :param torch.Tensor index: The receiver of each message, with shape
            ``[E]``. It is required.
        :param torch.Tensor ptr: The receivers in compressed form, passed by
            :class:`torch_geometric.nn.MessagePassing` together with
            ``index``. Default is ``None``.
        :param int dim_size: The number of receivers. Default is ``None``.
        :param int dim: The edge dimension of ``x``. Default is -2.
        :param dict kwargs: Additional arguments, not used.
        :return: The aggregated messages, with shape ``[*, dim_size, F_v]``.
        :rtype: torch.Tensor
        """
        weight = self.normalization(
            self.score(x), index, num_nodes=dim_size, dim=dim
        )
        value = x if self.value is None else self.value(x)
        return self.reduce(
            weight * value, index, ptr, dim_size, dim, reduce="sum"
        )
