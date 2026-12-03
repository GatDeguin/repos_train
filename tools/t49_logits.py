"""Logit composition for the T49 isolated research pilot."""

def combine_logits(prior, visual, prior_weight):
    """Allow learned visual evidence to exceed any fixed language-prior margin."""
    return visual + prior_weight * prior
