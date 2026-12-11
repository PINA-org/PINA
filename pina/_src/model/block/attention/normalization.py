"""Module for the normalizations of the graph attention."""

import torch


def gated_sum(score, index, num_nodes, dim):
    r"""
    Sum aggregation with a gate per message.

    Each message is weighted by :math:`\sigma(s_{ij}) \in (0, 1)` and the
    messages are summed, so the number of neighbours still counts, as in the
    ``"add"`` aggregation. With all the gates equal to one it is the sum.

    :param torch.Tensor score: The scores, with shape ``[*, E, n_heads]``.
    :param torch.Tensor index: The receiver of each edge, with shape ``[E]``.
        Not used, kept for the common signature.
    :param int num_nodes: The number of nodes. Not used.
    :param int dim: The edge dimension of ``score``. Not used.
    :return: The weights, with the shape of ``score``.
    :rtype: torch.Tensor
    """
    return torch.sigmoid(score)


def gated_mean(score, index, num_nodes, dim):
    r"""
    Mean aggregation with a gate per message.

    Each message is weighted by :math:`\sigma(s_{ij}) \in (0, 1)` and divided
    by the number of neighbours of the receiver, as in the ``"mean"``
    aggregation. Unlike the softmax, the gates do not compete: they can be all
    close to one or all close to zero.

    :param torch.Tensor score: The scores, with shape ``[*, E, n_heads]``.
    :param torch.Tensor index: The receiver of each edge, with shape ``[E]``.
    :param int num_nodes: The number of nodes.
    :param int dim: The edge dimension of ``score``. Not used.
    :return: The weights, with the shape of ``score``.
    :rtype: torch.Tensor
    """
    degree = torch.bincount(index, minlength=num_nodes).clamp_min(1)
    return torch.sigmoid(score) / degree[index].unsqueeze(-1)
