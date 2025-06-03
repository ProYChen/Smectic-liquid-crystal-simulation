import jax
import jax.numpy as jnp
from jax import grad, jit
import optax
from functools import partial
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from jax.scipy.signal import convolve2d


def conv2d_same(rho, kernel_2d):
    """
    2D convolution with 'same' padding using JAX.
    Input:
      - rho: (H, W)
      - kernel_2d: (kh, kw)
    Output:
      - (H, W)
    """
    kh, kw = kernel_2d.shape
    pad_h = kh // 2
    pad_w = kw // 2

    rho_padded = jnp.pad(rho, [(pad_h, pad_h), (pad_w, pad_w)], mode='edge')


    # Reshape for lax.conv: (1, H, W, 1)
    rho_input = rho_padded[jnp.newaxis, ..., jnp.newaxis]
    kernel_input = kernel_2d[..., jnp.newaxis, jnp.newaxis]  # (kh, kw, 1, 1)

    convolved = jax.lax.conv_general_dilated(
        rho_input,
        kernel_input,
        window_strides=(1, 1),
        padding='VALID',
        dimension_numbers=('NHWC', 'HWIO', 'NHWC')
    )

    return convolved[0, ..., 0]


def hessian_2D_4th_order(rho, dx):
    d2_kernel_1d = jnp.array([[-1, 16, -30, 16, -1]]) / (12 * dx**2)
    dxy_kernel = jnp.array([
        [1, -8, 0, 8, -1],
        [-8, 64, 0, -64, 8],
        [0, 0, 0, 0, 0],
        [8, -64, 0, 64, -8],
        [-1, 8, 0, -8, 1]
    ]) / (144 * dx**2)

    d2x = conv2d_same(rho, d2_kernel_1d.reshape(-1, 1))  # (5, 1)
    d2y = conv2d_same(rho, d2_kernel_1d.reshape(1, -1))  # (1, 5)
    dxy = conv2d_same(rho, dxy_kernel)                  # (5, 5)

    hess = jnp.zeros(rho.shape + (2, 2))
    hess = hess.at[..., 0, 0].set(d2x)
    hess = hess.at[..., 1, 1].set(d2y)
    hess = hess.at[..., 0, 1].set(dxy)
    hess = hess.at[..., 1, 0].set(dxy)
    return hess


def Q0(n, S0):
    n = jnp.array(n)
    return S0 * (jnp.outer(n, n) - jnp.eye(2) / 2)

def update_Q_with_rho_jax_2D(Q, rho):
    # Q_updated = rho * (Q + I/2)
    I = jnp.eye(2) / 2.0
    # Broadcast rho to shape (Nx,Ny,1,1)
    rho_expanded = rho[..., None, None]
    return rho_expanded * (Q + I)


def compute_gradient_Q_2D_jax_4th(Q, dx):
    """
    Compute ∂_k Q_ij using 4th-order finite differences on a 2D grid.

    Parameters:
        Q: jnp.ndarray of shape (Nx, Ny, 2, 2)
        dx: float, spatial resolution

    Returns:
        grad_Q: jnp.ndarray of shape (Nx, Ny, 2, 2, 2)
                grad_Q[..., i, j, k] = ∂_k Q_ij
    """

    def grad_axis(arr, axis):
        # 4th-order central difference: f'(x) ≈ (−f(x+2) + 8f(x+1) − 8f(x−1) + f(x−2)) / (12*dx)
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (2, 2)
        arr_padded = jnp.pad(arr, pad, mode='edge')

        rolled_m2 = jnp.roll(arr_padded, -2, axis=axis)
        rolled_m1 = jnp.roll(arr_padded, -1, axis=axis)
        rolled_p1 = jnp.roll(arr_padded, 1, axis=axis)
        rolled_p2 = jnp.roll(arr_padded, 2, axis=axis)

        sl = [slice(2, -2) if i == axis else slice(None) for i in range(arr.ndim)]
        central = (-rolled_p2[tuple(sl)] + 8 * rolled_p1[tuple(sl)]
                   - 8 * rolled_m1[tuple(sl)] + rolled_m2[tuple(sl)]) / (12 * dx)
        return central

    # Initialize gradient array
    Nx, Ny = Q.shape[:2]
    grad_Q = jnp.empty((Nx, Ny, 2, 2, 2))  # (Nx, Ny, i, j, k)

    # Compute for each Q_ij component
    for i in range(2):
        for j in range(2):
            Qij = Q[..., i, j]
            grad_x = grad_axis(Qij, axis=0)
            grad_y = grad_axis(Qij, axis=1)
            grad_Q = grad_Q.at[..., i, j, 0].set(grad_x)
            grad_Q = grad_Q.at[..., i, j, 1].set(grad_y)

    return grad_Q

def compute_gradient_Q_2D_jax(Q, dx):
    """
    Compute ∂_k Q_ij for all i,j,k on a 2D grid using jnp.gradient.

    Q shape: (Nx, Ny, 2, 2)
    Returns: grad_Q shape (Nx, Ny, 2, 2, 2), where:
             grad_Q[..., i, j, k] = ∂_k Q_ij
    """
    Nx, Ny = Q.shape[:2]
    grad_Q = jnp.empty((Nx, Ny, 2, 2, 2))

    for i in range(2):
        for j in range(2):
            grads = jnp.gradient(Q[..., i, j], dx)  # grads[k] = ∂_k Q_ij
            for k in range(2):
                grad_Q = grad_Q.at[..., i, j, k].set(grads[k])
    return grad_Q

def compute_nabla_Q_squared_jax_2D(Q, dx):
    grad_Q = compute_gradient_Q_2D_jax_4th(Q, dx)
    # sum over i,j,k of (∂_k Q_ij)^2
    return jnp.einsum('...ijk,...ijk->...', grad_Q, grad_Q)


def energy_density_bulk_2D(rho, Q, params):
    """
    Compute bulk energy density for 2D smectic-A LC.

    Inputs:
    - rho: (Nx, Ny), scalar field
    - Q: (Nx, Ny, 2, 2), symmetric traceless tensor field
    - params: object with attributes dx, a, b, c, q, B, K, l

    Returns:
    - f_total: (Nx, Ny), total energy density at each point
    """
    dx = params.dx
    a, b, c = params.a, params.b, params.c
    q, B, K = params.q, params.B, params.K
    l = params.l

    # Smectic phase: density term
    f_phase = a / 2 * rho**2 + b / 3 * rho**3 + c / 4 * rho**4

    # Hessian ∂i∂j rho: shape (Nx, Ny, 2, 2)
    D2_rho = hessian_2D_4th_order(rho, dx)

    # Update Q with rho if required (e.g., if coupling exists)
    Q_updated = update_Q_with_rho_jax_2D(Q, rho)  # shape (Nx, Ny, 2, 2)

    # Tensor T_ij = ∂i∂j rho + q^2 * Q_ij
    T = D2_rho + q**2 * Q_updated  # shape (Nx, Ny, 2, 2)

    # Contraction T_ij * T_ij(?) T is symmetric anyway
    T_squared = jnp.einsum('...ij,...ij->...', T, T)  # shape (Nx, Ny)

    # Gradient energy of Q
    DQ_squared = compute_nabla_Q_squared_jax_2D(Q, dx)  # shape (Nx, Ny)

    f_smectic = B * T_squared + K / 2 * DQ_squared

    # Nematic phase free energy
    tr_Q2 = jnp.einsum('...ij,...ji->...', Q, Q)  # Tr(Q^2)
    QQ = jnp.einsum('...ij,...jk->...ik', Q, Q)
    tr_Q3 = jnp.einsum('...ij,...ji->...', QQ, Q)  # Tr(Q^3)

    f_nematic = l * (-0.5 * tr_Q2 - (1/3) * tr_Q3 + 0.5 * tr_Q2**2)

    return f_phase + f_smectic + f_nematic  # shape (Nx, Ny)


def anchoring_energy_mixed_2D(Q, params):
    """
    Apply mixed anchoring in 2D:
    - Homeotropic at y = 0 (n = [0, 1])
    - Planar at y = Ny - 1 (n = [1, 0])

    Inputs:
    - Q: (Nx, Ny, 2, 2) tensor field
    - params: object with .W and .S0

    Returns:
    - f_anch: (Nx, Ny) energy density
    """
    W = params.W
    S0 = params.S0

    Nx, Ny = Q.shape[:2]
    f_anch = jnp.zeros((Nx, Ny))

    # Homeotropic at y = 0
    n_homeo = jnp.array([0.0, 1.0])
    Q_homeo = Q0(n_homeo, S0)  # shape (2, 2)
    diff_y0 = Q[:, 0, :, :] - Q_homeo  # shape (Nx, 2, 2)
    anch_y0 = 0.5 * W * jnp.sum(diff_y0**2, axis=(-2, -1))  # shape (Nx,)
    f_anch = f_anch.at[:, 0].set(anch_y0)

    # Planar at y = Ny-1
    n_planar = jnp.array([1.0, 0.0])
    Q_planar = Q0(n_planar, S0)
    diff_yN = Q[:, -1, :, :] - Q_planar
    anch_yN = 0.5 * W * jnp.sum(diff_yN**2, axis=(-2, -1))  # shape (Nx,)
    f_anch = f_anch.at[:, -1].set(anch_yN)

    return f_anch  # shape (Nx, Ny)


def total_free_energy_2D(fields, params):
    """
    Compute total free energy for a 2D system:
    - fields: shape (Nx, Ny, 3), last dim is [rho, Qxx, Qxy]
    - params: contains dx, and energy parameters

    Returns:
        total_energy: scalar
    """
    dx = params.dx

    # Unpack fields
    rho = fields[..., 0]         # shape (Nx, Ny)
    Qxx = fields[..., 1]
    Qxy = fields[..., 2]
    Qyy = -Qxx                   # enforce traceless Q

    # Construct full 2×2 Q tensor
    Q = jnp.stack([
        jnp.stack([Qxx, Qxy], axis=-1),  # row 0
        jnp.stack([Qxy, Qyy], axis=-1)   # row 1
    ], axis=-2)  # shape (Nx, Ny, 2, 2)

    # Compute bulk free energy density
    f_bulk = energy_density_bulk_2D(rho, Q, params)  # shape (Nx, Ny)

    # Compute anchoring energy density
    f_anch = anchoring_energy_mixed_2D(Q, params)    # shape (Nx, Ny)

    # Integrate energy over the grid
    E_bulk = jnp.sum(f_bulk) * dx**2
    E_anch = jnp.sum(f_anch) * dx  # anchoring is applied along edges (1D lines)

    total_energy = E_bulk + E_anch
    return total_energy


def compute_director_field_2D(fields):
    """
    Compute the director field from a 2D Q tensor field.
    
    Parameters:
        fields: jnp.ndarray of shape (Nx, Ny, 3), with components [rho, Qxx, Qxy]

    Returns:
        n_field: jnp.ndarray of shape (Nx, Ny, 2), unit director vectors
    """
    Qxx = fields[..., 1]
    Qxy = fields[..., 2]
    Qyy = -Qxx  # traceless condition

    # Construct Q tensor: shape (Nx, Ny, 2, 2)
    Q = jnp.stack([
        jnp.stack([Qxx, Qxy], axis=-1),
        jnp.stack([Qxy, Qyy], axis=-1)
    ], axis=-2)

    # Find the eigenvector corresponding to the largest eigenvalue
    def get_n(Qij):
        # Ensure eigen decomposition on CPU (avoids XLA GPU fallback issues)
        with jax.default_device(jax.devices("cpu")[0]):
            vals, vecs = jnp.linalg.eigh(Qij)
        return vecs[:, -1]  # principal eigenvector

    get_n_vmap = jax.vmap(jax.vmap(get_n, in_axes=0), in_axes=0)
    n_field = get_n_vmap(Q)  # shape (Nx, Ny, 2)

    return n_field


def plot_and_save_all(fields, params, spacing=4, rod_length=0.8):
    rho = np.array(fields[..., 0])

    Qxx = fields[..., 1]
    Qxy = fields[..., 2]
    Qyy = -Qxx  # traceless condition

    # Construct Q tensor: shape (Nx, Ny, 2, 2)
    Q = jnp.stack([
        jnp.stack([Qxx, Qxy], axis=-1),
        jnp.stack([Qxy, Qyy], axis=-1)
    ], axis=-2)

    energy_density = np.array(energy_density_bulk_2D(rho, Q, params))

    del Q, Qxx, Qyy, Qxy
    
    n_field = np.array(compute_director_field_2D(fields))
    n_xy = n_field[..., :2]

    Nx, Ny = rho.shape

    # Normalize fields for plotting
    rho_min, rho_max = rho.min(), rho.max()
    rho_norm = (rho - rho_min) / (rho_max - rho_min + 1e-12)

    energy_min, energy_max = energy_density.min(), energy_density.max()
    energy_norm = (energy_density - energy_min) / (energy_max - energy_min + 1e-12)

    # Subsample for rods
    Xg, Yg = np.meshgrid(
        np.arange(0, Nx, spacing),
        np.arange(0, Ny, spacing),
        indexing='ij'
    )
    X = Xg.ravel()
    Y = Yg.ravel()

    n_sub = n_xy[::spacing, ::spacing].reshape(-1, 2)
    norm = np.linalg.norm(n_sub, axis=-1, keepdims=True) + 1e-12
    n_unit = n_sub / norm

    dx = n_unit[:, 0] * rod_length / 2
    dy = n_unit[:, 1] * rod_length / 2

    # Director orientation for color
    theta = np.arctan2(n_unit[:, 1], n_unit[:, 0])
    angle_mod_pi = np.mod(2 * theta, 2 * np.pi)
    color_values = angle_mod_pi / (2 * np.pi)

    # --- Create figure with 3 vertically stacked subplots ---
    fig, axes = plt.subplots(3, 1, figsize=(7, 14), sharex=True, sharey=True,
                             gridspec_kw={"height_ratios": [1, 1, 1], "hspace": 0.3})

    # Subplot 1: Density
    im0 = axes[0].imshow(rho_norm.T, origin='lower', cmap='viridis', extent=[0, Nx, 0, Ny])
    axes[0].set_title('Normalized Density Field ρ')
    axes[0].set_ylabel('Y')
    axes[0].set_aspect('equal')
    cbar0 = plt.colorbar(im0, ax=axes[0], orientation='horizontal', pad=0.15, aspect=40)
    cbar0.set_label('Normalized ρ')

    # Subplot 2: Director field
    axes[1].set_title('Director Field (Colored by Orientation)')
    axes[1].set_ylabel('Y')
    axes[1].set_aspect('equal')

    cmap = plt.cm.hsv
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))

    for x, y, dxi, dyi, c in zip(X, Y, dx, dy, color_values):
        axes[1].plot([x - dxi, x + dxi], [y - dyi, y + dyi],
                     color=cmap(c), linewidth=1.2)

    cbar1 = plt.colorbar(sm, ax=axes[1], orientation='horizontal', pad=0.15, aspect=40)
    cbar1.set_label('Director Orientation (θ mod π)')

    # Subplot 3: Energy density
    im2 = axes[2].imshow(energy_norm.T, origin='lower', cmap='inferno', extent=[0, Nx, 0, Ny])
    axes[2].set_title('Normalized Energy Density')
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    axes[2].set_aspect('equal')
    cbar2 = plt.colorbar(im2, ax=axes[2], orientation='horizontal', pad=0.15, aspect=40)
    cbar2.set_label('Normalized Energy Density')

    plt.tight_layout()

     # --- Save figure ---
    dx_val = params.dx
    a_val = params.a
    c_val = params.c
    q_val = params.q
    B_val = params.B
    K_val = params.K
    l_val = params.l
    W_val = params.W
    filename = f"rho_director_a{a_val:.3f}_c{c_val:.3f}_q{q_val:.3f}_B{B_val:.4f}_K{K_val:.3f}_l{l_val:.3f}_W{W_val:.3f}.png"
    plt.savefig('./images/' + filename, dpi=300)
    print(f"Saved figure to {filename}")

    plt.close()




def init_director_x_random_rho(shape, S0, key, rho_mean=0.0, rho_std=0.1):
    """
    Initialize fields with:
      - rho random Gaussian with mean rho_mean and std rho_std (shape Nx, Ny)
      - Q tensor for director along x (Qxx, Qxy)
    
    Parameters:
        shape: tuple (Nx, Ny, n_fields=3) for fields [rho, Qxx, Qxy]
        S0: scalar order parameter amplitude
        key: jax.random.PRNGKey for reproducibility
        rho_mean: mean of rho Gaussian noise
        rho_std: std deviation of rho Gaussian noise
    
    Returns:
        fields: jnp.ndarray, shape (Nx, Ny, 3)
    """
    Nx, Ny, n_fields = shape
    assert n_fields == 3, "Expected 3 fields: [rho, Qxx, Qxy]"

    # Random rho with zero mean (or rho_mean)
    rho = rho_std * jax.random.normal(key, (Nx, Ny)) + rho_mean

    # Subtract mean to enforce zero mean
    rho -= jnp.mean(rho)

    # Director along x: Q tensor components
    Qxx = jnp.full((Nx, Ny), 0.5 * S0)
    Qxy = jnp.zeros((Nx, Ny))  # zero off-diagonal component for director along x

    # Pack into fields array
    fields = jnp.stack([rho, Qxx, Qxy], axis=-1)
    return fields

def minimization_protocol(flat_init, shape, params, steps):
    @partial(jax.jit, static_argnums=(1,))
    def loss_fn(flat_fields, shape):
        fields = flat_fields.reshape(shape)
        return total_free_energy_2D(fields, params)  # use global params
            
    grad_fn = jax.jit(jax.grad(loss_fn))
            
            # --- Optax optimizer ---
    optimizer = optax.adam(learning_rate=1e-2)
    opt_state = optimizer.init(flat_init)
            
            # --- Optimization loop ---
    @jax.jit
    def update(opt_state, flat_fields):
        loss, grads = jax.value_and_grad(loss_fn)(flat_fields, shape)
        updates, opt_state = optimizer.update(grads, opt_state)
        flat_fields = optax.apply_updates(flat_fields, updates)
            
                # enforce zero mean rho
        fields = flat_fields.reshape(shape)
        rho = fields[..., 0]
        rho -= jnp.mean(rho)
        fields = fields.at[..., 0].set(rho)
        flat_fields = fields.ravel()
            
        return flat_fields, opt_state, loss
            
            # --- Main optimization loop ---
    flat_fields = flat_init
    for step in range(steps):
        flat_fields, opt_state, loss = update(opt_state, flat_fields)
        #if step % 50 == 0:
            #print(f"Step {step}, Loss: {loss:.6f}")

    fields = flat_fields.reshape(shape)

    return fields