"""Module for the dense attention block."""

import torch
from pina._src.model.block.attention.base_attention import BaseAttention


class DenseAttention(BaseAttention):
    r"""
    Attention between all the pairs of tokens.

    Every token :math:`i` attends to every token :math:`j` of the same set:

    .. math::
        \mathbf{y}_i = \sum_{j=1}^{N} \underset{j}{\mathrm{softmax}}
        \big(s(i, j)\big) \, v(j).

    The tokens are on the second to last dimension, ``[*, N, F]``, and the
    leading dimensions are independent. The pairs are built by broadcasting,
    so the memory grows as :math:`N^2`: the block is suited to small sets of
    tokens, e.g. time steps or latent tokens. The value is computed once per
    sender: it receives only the ``_j`` tensors, and no ``edge_attr``.

    With a constant score the weights are :math:`1/N` and the block returns
    the mean of the values. With
    :class:`~pina.model.block.attention.DotProductScore` and a linear value it
    computes the scaled dot-product attention of Vaswani et al.

    .. seealso::

        **Original reference**: Vaswani, A., Shazeer, N., Parmar, N.,
        Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., Polosukhin, I.
        (2017). *Attention Is All You Need*. In Advances in Neural Information
        Processing Systems (NeurIPS 2017).
        DOI: `<https://doi.org/10.48550/arXiv.1706.03762>`_.

    :Example:

        >>> import torch
        >>> from pina.model.block.attention import (
        ...     DenseAttention, DotProductScore
        ... )
        >>> attention = DenseAttention(
        ...     DotProductScore(16, 16, 16, n_heads=4),
        ...     torch.nn.Linear(16, 16),
        ...     n_heads=4,
        ...     value_inputs=["x_j"],
        ... )
        >>> x = torch.randn(3, 10, 16)
        >>> y = attention(x=x)
    """

    def forward(self, **nodes):
        """
        Forward pass of the block.

        :param dict nodes: The token tensors, by name, each with shape
            ``[*, N, F]``.
        :return: The weighted sum of the values, with shape ``[*, N, dim]``.
        :rtype: torch.Tensor
        """
        # Pairs (i, j) by broadcasting: receivers on dim -3, senders on dim -2
        pairs = {"edge_attr": None}
        for name, t in nodes.items():
            pairs[f"{name}_i"] = t.unsqueeze(-2)
            pairs[f"{name}_j"] = t.unsqueeze(-3)

        # Scores [*, N, N, n_heads], softmax over the senders j
        weight = torch.softmax(self.compute_score(pairs), dim=-2)

        # Values once per sender, split into heads: [*, N, n_heads, head_dim]
        value = self.compute_value({f"{n}_j": t for n, t in nodes.items()})
        value = value.reshape(value.shape[:-1] + (self.n_heads, -1))

        out = torch.einsum("...ijh,...jhd->...ihd", weight, value)
        return out.flatten(start_dim=-2)
