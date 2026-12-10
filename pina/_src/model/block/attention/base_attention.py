"""Module for the base attention block."""

import torch
from pina._src.core.utils import check_consistency, check_positive_integer


def broadcast_cat(*tensors):
    """
    Concatenate tensors on the last dimension, broadcasting the other ones.

    ``None`` entries are skipped. In the dense attention the receiver tensors
    have shape ``[*, N, 1, F]`` and the sender tensors ``[*, 1, N, F]``, so the
    result has shape ``[*, N, N, F_1 + F_2 + ...]``. On a graph all the tensors
    already have shape ``[*, E, F]`` and this is a plain concatenation.

    :param torch.Tensor tensors: The tensors to concatenate.
    :return: The concatenated tensor.
    :rtype: torch.Tensor
    """
    tensors = [t for t in tensors if t is not None]
    shape = torch.broadcast_shapes(*(t.shape[:-1] for t in tensors))
    return torch.cat([t.expand(*shape, t.shape[-1]) for t in tensors], dim=-1)


class BaseAttention(torch.nn.Module):
    r"""
    Base class for the attention blocks.

    An attention block computes, for each receiver :math:`i`, a weighted sum
    of the values of its senders :math:`j`:

    .. math::
        \mathbf{y}_i = \sum_j w_{ij} \, v(i, j), \qquad
        w_{ij} = \underset{j}{\mathrm{softmax}}\big(s(i, j)\big),

    where the score :math:`s` and the value :math:`v` are modules. The
    subclasses define which pairs are compared: all of them
    (:class:`~pina.model.block.attention.DenseAttention`) or the edges of a
    graph (:class:`~pina.model.block.attention.GraphAttention`).

    The node tensors are passed by name, e.g. ``x=state, c=controls``. For
    each pair, each tensor ``t`` gives ``t_i`` (receiver) and ``t_j``
    (sender), and the graph attention also gives ``edge_attr``. The score and
    the value can be:

    - any network taking one tensor, such as :class:`torch.nn.Linear` or
      :class:`~pina.model.FeedForward`, with ``score_inputs`` /
      ``value_inputs`` naming the pair tensors concatenated as its input;
    - a module taking the pair tensors by name (``score_inputs=None``), such
      as :class:`~pina.model.block.attention.DotProductScore`.

    The score returns ``[..., n_heads]``; the value returns ``[..., dim]``,
    split into ``n_heads`` groups of channels.
    """

    def __init__(
        self, score, value, n_heads=1, score_inputs=None, value_inputs=None
    ):
        """
        Initialization of the :class:`BaseAttention` class.

        :param torch.nn.Module score: The score module, returning one score
            per head.
        :param value: The value module, or any callable taking the pair
            tensors by name, e.g. the ``message`` method of a message-passing
            layer.
        :type value: torch.nn.Module | Callable
        :param int n_heads: The number of heads. Default is 1.
        :param list[str] score_inputs: The names of the pair tensors
            concatenated and passed to ``score``. If ``None``, ``score``
            receives all the pair tensors by name. Default is ``None``.
        :param list[str] value_inputs: The names of the pair tensors
            concatenated and passed to ``value``. If ``None``, ``value``
            receives all the pair tensors by name. Default is ``None``.
        :raises AssertionError: If ``n_heads`` is not a positive integer.
        :raises ValueError: If ``score_inputs`` or ``value_inputs`` is not a
            list of strings.
        """
        super().__init__()

        # Check values
        check_positive_integer(n_heads, strict=True)
        if score_inputs is not None:
            check_consistency(score_inputs, str)
        if value_inputs is not None:
            check_consistency(value_inputs, str)

        self.score = score
        self.value = value
        self.n_heads = n_heads
        self.score_inputs = score_inputs
        self.value_inputs = value_inputs

    def compute_score(self, pairs):
        """
        Compute the scores of the pairs.

        :param dict pairs: The pair tensors, by name.
        :return: The scores, with shape ``[..., n_heads]``.
        :rtype: torch.Tensor
        """
        if self.score_inputs is None:
            return self.score(**pairs)
        inputs = [pairs[name] for name in self.score_inputs]
        return self.score(broadcast_cat(*inputs))

    def compute_value(self, pairs):
        """
        Compute the values of the pairs, or of the senders in the dense
        attention.

        :param dict pairs: The pair tensors, by name.
        :return: The values, with shape ``[..., dim]``.
        :rtype: torch.Tensor
        """
        if self.value_inputs is None:
            return self.value(**pairs)
        inputs = [pairs[name] for name in self.value_inputs]
        return self.value(broadcast_cat(*inputs))
