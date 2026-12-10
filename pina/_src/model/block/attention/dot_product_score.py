"""Module for the dot-product score of the attention."""

import torch
from pina._src.core.utils import check_consistency, check_positive_integer


class DotProductScore(torch.nn.Module):
    r"""
    Scaled dot-product score, one per head.

    The query of the receiver and the key of the sender are projected and
    multiplied channel by channel; the channels of each head are summed:

    .. math::
        s_{ij}^h = \frac{1}{\sqrt{d}} \sum_{c \in h}
        (W_q \mathbf{q}_i)_c \, (W_k \mathbf{k}_j)_c \, (W_e \mathbf{e}_{ij})_c,

    where :math:`d` is the dimension of a head and the edge term
    :math:`W_e \mathbf{e}_{ij}` is used only if ``edge_dim`` is given, as in
    the Graph Transformer of Dwivedi and Bresson. The score takes the pair
    tensors by name: use it with ``score_inputs=None``.

    :Example:

        >>> import torch
        >>> from pina.model.block.attention import DotProductScore
        >>> score = DotProductScore(16, 16, 16, n_heads=4)
        >>> x_i, x_j = torch.randn(30, 16), torch.randn(30, 16)
        >>> s = score(x_i=x_i, x_j=x_j)
    """

    def __init__(
        self,
        query_dim,
        key_dim,
        dim,
        n_heads=1,
        edge_dim=None,
        query="x_i",
        key="x_j",
    ):
        """
        Initialization of the :class:`DotProductScore` class.

        :param int query_dim: The dimension of the query tensor.
        :param int key_dim: The dimension of the key tensor.
        :param int dim: The dimension of the projections, split into heads.
        :param int n_heads: The number of heads. Default is 1.
        :param int edge_dim: The dimension of the edge features. If ``None``,
            the edges are not used. Default is ``None``.
        :param str query: The name of the receiver tensor used as query.
            Default is ``"x_i"``.
        :param str key: The name of the sender tensor used as key.
            Default is ``"x_j"``.
        :raises AssertionError: If ``query_dim``, ``key_dim``, ``dim`` or
            ``n_heads`` is not a positive integer.
        :raises ValueError: If ``dim`` is not divisible by ``n_heads``.
        """
        super().__init__()

        # Check values
        for value in (query_dim, key_dim, dim, n_heads):
            check_positive_integer(value, strict=True)
        check_consistency([query, key], str)
        if dim % n_heads:
            raise ValueError(
                f"dim ({dim}) must be divisible by n_heads ({n_heads})."
            )

        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.query, self.key = query, key
        self.q = torch.nn.Linear(query_dim, dim)
        self.k = torch.nn.Linear(key_dim, dim)
        self.e = None
        if edge_dim is not None:
            self.e = torch.nn.Linear(edge_dim, dim)

    def forward(self, **pairs):
        """
        Compute the scores.

        :param dict pairs: The pair tensors, by name; it must contain
            ``query`` and ``key``, and ``edge_attr`` if ``edge_dim`` is given.
        :return: The scores, with shape ``[..., n_heads]``.
        :rtype: torch.Tensor
        """
        score = self.q(pairs[self.query]) * self.k(pairs[self.key])
        score = score / self.head_dim**0.5
        if self.e is not None:
            score = score * self.e(pairs["edge_attr"])
        heads = score.shape[:-1] + (self.n_heads, self.head_dim)
        return score.reshape(heads).sum(dim=-1)
