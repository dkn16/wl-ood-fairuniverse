"""Full-covariance Gaussian likelihood and marginal predictive uncertainties."""
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


def full_cov_logpdf(mean, chol, value):
    """Per-example log N(value | mean, chol @ chol.T), with batched Cholesky factors."""
    z = solve_triangular(chol, (value - mean)[..., None], lower=True)[..., 0]
    logdet = jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)
    return -0.5 * jnp.sum(z * z, axis=-1) - logdet - 0.5 * mean.shape[-1] * jnp.log(2 * jnp.pi)


def marginal_std(chol):
    """Marginal standard deviations include off-diagonal entries of each row."""
    return jnp.sqrt(jnp.sum(chol * chol, axis=-1))


def two_parameter_output(output, full_covariance=False):
    """Decode [mu0, mu1, log L00, L10, log L11] or the diagonal four-output head."""
    mean = output[..., :2]
    if not full_covariance:
        return mean, jnp.exp(jnp.clip(output[..., 2:], -7, 5))
    if output.shape[-1] != 5: raise ValueError('Full covariance requires five head outputs')
    row0 = jnp.stack([jnp.exp(jnp.clip(output[..., 2], -7, 5)), jnp.zeros_like(output[..., 2])], axis=-1)
    row1 = jnp.stack([output[..., 3], jnp.exp(jnp.clip(output[..., 4], -7, 5))], axis=-1)
    return mean, jnp.stack([row0, row1], axis=-2)
