"""JAX (jax.lax.scan) port of the converter closed loop. See closed_loop.py."""
import jax

jax.config.update('jax_platform_name', 'cpu')
