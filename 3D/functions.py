import jax
import jax.numpy as jnp
from jax import grad, jit
import optax
from functools import partial
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import os
from matplotlib.collections import LineCollection
import matplotlib.cm as cm
from jax.numpy.fft import fftn, ifftn

# -------------- Helpers --------------

def conv3d_same(rho, kernel_3d):
    """
    3D convolution with 'same' padding using JAX.
    Input:
      - rho: (D, H, W)
      - kernel_3d: (kd, kh, kw)
    Output:
      - (D, H, W)
    """
    kd, kh, kw = kernel_3d.shape
    pad_d = kd // 2
    pad_h = kh // 2
    pad_w = kw // 2

    rho_padded = jnp.pad(rho, [(pad_d, pad_d), (pad_h, pad_h), (pad_w, pad_w)], mode='edge')

    # Reshape for lax.conv: (1, D, H, W, 1)
    rho_input = rho_padded[jnp.newaxis, ..., jnp.newaxis]
    kernel_input = kernel_3d[..., jnp.newaxis, jnp.newaxis]  # (kd, kh, kw, 1, 1)

    convolved = jax.lax.conv_general_dilated(
        rho_input,
        kernel_input,
        window_strides=(1, 1, 1),
        padding='VALID',
        dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
    )

    return convolved[0, ..., 0]
    
def hessian_3D_4th_order(rho, dx):
    """
    Compute the 3D Hessian matrix using 4th-order central finite differences.
    Returns hessian of shape (D, H, W, 3, 3)
    """
    d2_kernel_1d = jnp.array([[-1, 16, -30, 16, -1]]) / (12 * dx**2)

    # Second partials
    d2x = conv3d_same(rho, d2_kernel_1d.reshape(-1, 1, 1))  # ∂²/∂x²
    d2y = conv3d_same(rho, d2_kernel_1d.reshape(1, -1, 1))  # ∂²/∂y²
    d2z = conv3d_same(rho, d2_kernel_1d.reshape(1, 1, -1))  # ∂²/∂z²

    # Mixed partial derivative stencil (standard 4th-order)
    d2_mixed_2D = jnp.array([
        [1, -8, 0, 8, -1],
        [-8, 64, 0, -64, 8],
        [0, 0, 0, 0, 0],
        [8, -64, 0, 64, -8],
        [-1, 8, 0, -8, 1]
    ]) / (144 * dx**2)

    # Mixed second derivatives using reshaped 2D kernels
    dxy = conv3d_same(rho, d2_mixed_2D.reshape(5, 5, 1))  # ∂²/∂x∂y
    dyz = conv3d_same(rho, d2_mixed_2D.reshape(1, 5, 5))  # ∂²/∂y∂z
    dxz = conv3d_same(rho, d2_mixed_2D.reshape(5, 1, 5))  # ∂²/∂x∂z

    # Assemble full Hessian tensor
    hess = jnp.zeros(rho.shape + (3, 3))
    hess = hess.at[..., 0, 0].set(d2x)
    hess = hess.at[..., 1, 1].set(d2y)
    hess = hess.at[..., 2, 2].set(d2z)
    hess = hess.at[..., 0, 1].set(dxy)
    hess = hess.at[..., 1, 0].set(dxy)
    hess = hess.at[..., 1, 2].set(dyz)
    hess = hess.at[..., 2, 1].set(dyz)
    hess = hess.at[..., 0, 2].set(dxz)
    hess = hess.at[..., 2, 0].set(dxz)
    return hess

def hessian_3D_4th_order_avg(rho, dx):
    """
    Compute the 3D Hessian matrix of scalar field rho using the average of 
    4th-order central and 4th-order forward finite differences.
    Returns hessian of shape (D, H, W, 3, 3)
    """
    def d2_axis_central(arr, axis):
        kernel = jnp.array([-1, 16, -30, 16, -1]) / (12 * dx**2)
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (2, 2)
        arr_padded = jnp.pad(arr, pad, mode='edge')
        slices = [slice(2, -2) if i == axis else slice(None) for i in range(arr.ndim)]
        return sum(kernel[i] * jnp.roll(arr_padded, shift=i-2, axis=axis)[tuple(slices)] for i in range(5))

    def d2_axis_forward(arr, axis):
        kernel = jnp.array([35, -104, 114, -56, 11]) / (12 * dx**2)
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (0, 4)
        arr_padded = jnp.pad(arr, pad, mode='edge')
        slices = [slice(0, arr.shape[axis]) if i == axis else slice(None) for i in range(arr.ndim)]
        return sum(kernel[i] * jnp.roll(arr_padded, shift=-i, axis=axis)[tuple(slices)] for i in range(5))

    def d2_axis_avg(arr, axis):
        return 0.5 * (d2_axis_central(arr, axis) + d2_axis_forward(arr, axis))

    # Diagonal second derivatives
    d2x = d2_axis_avg(rho, axis=0)
    d2y = d2_axis_avg(rho, axis=1)
    d2z = d2_axis_avg(rho, axis=2)

    # Mixed partials use fixed 2D kernel applied along planes

    def mixed_deriv_avg(arr, axes):  # axes = (i, j)
        ax1, ax2 = axes
        d2_mixed_2D = jnp.array([
            [1, -8, 0, 8, -1],
            [-8, 64, 0, -64, 8],
            [0, 0, 0, 0, 0],
            [8, -64, 0, 64, -8],
            [-1, 8, 0, -8, 1]
        ]) / (144 * dx**2)

        kernel_c = d2_mixed_2D
        kernel_f = jnp.pad(d2_mixed_2D, ((0, 0), (0, 0)))  # same kernel

        shape = [1, 1, 1]
        shape[ax1] = 5
        shape[ax2] = 5
        kernel_c = kernel_c.reshape(shape)
        kernel_f = kernel_f.reshape(shape)

        # Use conv3d_same with kernel_c and kernel_f
        central = conv3d_same(rho, kernel_c)
        forward = conv3d_same(rho, kernel_f)  # technically same kernel, but edge modes can differ
        return 0.5 * (central + forward)

    dxy = mixed_deriv_avg(rho, (0, 1))
    dxz = mixed_deriv_avg(rho, (0, 2))
    dyz = mixed_deriv_avg(rho, (1, 2))

    # Assemble full Hessian tensor
    hess = jnp.zeros(rho.shape + (3, 3))
    hess = hess.at[..., 0, 0].set(d2x)
    hess = hess.at[..., 1, 1].set(d2y)
    hess = hess.at[..., 2, 2].set(d2z)
    hess = hess.at[..., 0, 1].set(dxy)
    hess = hess.at[..., 1, 0].set(dxy)
    hess = hess.at[..., 0, 2].set(dxz)
    hess = hess.at[..., 2, 0].set(dxz)
    hess = hess.at[..., 1, 2].set(dyz)
    hess = hess.at[..., 2, 1].set(dyz)
    return hess

def hessian_3D_fourier_padded(rho, dx, pad=8):
    """
    Compute Hessian of scalar field rho using Fourier transform with zero-padding.
    
    Args:
        rho: jnp.ndarray of shape (Nx, Ny, Nz)
        dx: grid spacing (assumed equal in all directions)
        pad: number of grid points to zero-pad on each side

    Returns:
        Hessian: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3)
    """
    Nx, Ny, Nz = rho.shape
    padded_rho = jnp.pad(rho, [(pad, pad), (pad, pad), (pad, pad)], mode='constant')

    Npx, Npy, Npz = padded_rho.shape
    kx = jnp.fft.fftfreq(Npx, dx) * 2 * jnp.pi
    ky = jnp.fft.fftfreq(Npy, dx) * 2 * jnp.pi
    kz = jnp.fft.fftfreq(Npz, dx) * 2 * jnp.pi

    KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')
    
    rho_k = fftn(padded_rho)

    # Compute all second derivatives in Fourier space
    d2x_k = -(KX ** 2) * rho_k
    d2y_k = -(KY ** 2) * rho_k
    d2z_k = -(KZ ** 2) * rho_k
    dxy_k = -KX * KY * rho_k
    dxz_k = -KX * KZ * rho_k
    dyz_k = -KY * KZ * rho_k

    # Inverse FFT to get back to real space
    d2x = jnp.real(ifftn(d2x_k))
    d2y = jnp.real(ifftn(d2y_k))
    d2z = jnp.real(ifftn(d2z_k))
    dxy = jnp.real(ifftn(dxy_k))
    dxz = jnp.real(ifftn(dxz_k))
    dyz = jnp.real(ifftn(dyz_k))

    # Crop the padded region to return to original size
    slices = (slice(pad, pad + Nx), slice(pad, pad + Ny), slice(pad, pad + Nz))
    d2x = d2x[slices]
    d2y = d2y[slices]
    d2z = d2z[slices]
    dxy = dxy[slices]
    dxz = dxz[slices]
    dyz = dyz[slices]

    # Assemble Hessian
    hess = jnp.zeros(rho.shape + (3, 3))
    hess = hess.at[..., 0, 0].set(d2x)
    hess = hess.at[..., 1, 1].set(d2y)
    hess = hess.at[..., 2, 2].set(d2z)
    hess = hess.at[..., 0, 1].set(dxy)
    hess = hess.at[..., 1, 0].set(dxy)
    hess = hess.at[..., 0, 2].set(dxz)
    hess = hess.at[..., 2, 0].set(dxz)
    hess = hess.at[..., 1, 2].set(dyz)
    hess = hess.at[..., 2, 1].set(dyz)

    return hess


def Q0(n, S0):
    n = jnp.array(n)
    return S0 * (jnp.outer(n, n) - jnp.eye(3) / 3)

def update_Q_with_rho_jax(Q, rho):
    # Q_updated = rho * (Q + I/3)
    I = jnp.eye(3) / 3.0
    # Broadcast rho to shape (Nx,Ny,Nz,1,1)
    rho_expanded = rho[..., None, None]
    return rho_expanded * (Q + I)


def compute_gradient_Q_3D_jax(Q, dx):
    """
    Compute ∂_k Q_ij for all i,j,k on a 3D grid using jnp.gradient.

    Q shape: (Nx, Ny, Nz, 3, 3)
    Returns: grad_Q shape (Nx, Ny, Nz, 3, 3, 3), where:
             grad_Q[..., i, j, k] = ∂_k Q_ij
    """
    grads = jnp.stack(jnp.gradient(Q, dx, axis=(0, 1, 2)), axis=-1)
    # grads[k] = ∂_k Q_ij, shape: (Nx, Ny, Nz, 3, 3), stack → (Nx, Ny, Nz, 3, 3, 3)
    return grads

def compute_gradient_Q_3D_jax_4th(Q, dx):
    """
    Compute ∂_k Q_ij using 4th-order finite difference on a 3D grid.

    Parameters:
        Q: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3)
        dx: float, spatial resolution

    Returns:
        grad_Q: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3, 3)
                grad_Q[..., i, j, k] = ∂_k Q_ij
    """

    def grad_axis(arr, axis):
        # Use 4th-order central difference: f'(x) ≈ (−f(x+2) + 8f(x+1) − 8f(x−1) + f(x−2)) / (12*dx)
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (2, 2)
        arr_padded = jnp.pad(arr, pad, mode='edge')

        rolled_m2 = jnp.roll(arr_padded, -2, axis=axis)
        rolled_m1 = jnp.roll(arr_padded, -1, axis=axis)
        rolled_p1 = jnp.roll(arr_padded, 1, axis=axis)
        rolled_p2 = jnp.roll(arr_padded, 2, axis=axis)

        # Center slice: skip the padded boundary
        sl = [slice(2, -2) if i == axis else slice(None) for i in range(arr.ndim)]
        central = (-rolled_p2[tuple(sl)] + 8 * rolled_p1[tuple(sl)]
                   - 8 * rolled_m1[tuple(sl)] + rolled_m2[tuple(sl)]) / (12 * dx)
        return central

    # Compute gradients along x, y, z
    grad_x = grad_axis(Q, axis=0)
    grad_y = grad_axis(Q, axis=1)
    grad_z = grad_axis(Q, axis=2)

    # Stack into last axis: (..., dQ/dx, dQ/dy, dQ/dz) → (..., 3)
    grad_Q = jnp.stack([grad_x, grad_y, grad_z], axis=-1)
    return grad_Q

def compute_gradient_Q_3D_jax_4th_avg(Q, dx):
    """
    Compute ∂_k Q_ij using the average of 4th-order central and forward finite differences.

    Parameters:
        Q: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3)
        dx: float, spatial resolution

    Returns:
        grad_Q: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3, 3)
                grad_Q[..., i, j, k] = ∂_k Q_ij
    """

    def grad_axis_central(arr, axis):
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (2, 2)
        arr_padded = jnp.pad(arr, pad, mode='edge')

        rolled_m2 = jnp.roll(arr_padded, -2, axis=axis)
        rolled_m1 = jnp.roll(arr_padded, -1, axis=axis)
        rolled_p1 = jnp.roll(arr_padded, 1, axis=axis)
        rolled_p2 = jnp.roll(arr_padded, 2, axis=axis)

        sl = [slice(2, -2) if i == axis else slice(None) for i in range(arr.ndim)]
        return (-rolled_p2[tuple(sl)] + 8 * rolled_p1[tuple(sl)]
                - 8 * rolled_m1[tuple(sl)] + rolled_m2[tuple(sl)]) / (12 * dx)

    def grad_axis_forward(arr, axis):
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (0, 4)
        arr_padded = jnp.pad(arr, pad, mode='edge')

        s0 = arr_padded
        s1 = jnp.roll(s0, -1, axis=axis)
        s2 = jnp.roll(s0, -2, axis=axis)
        s3 = jnp.roll(s0, -3, axis=axis)
        s4 = jnp.roll(s0, -4, axis=axis)

        sl = [slice(0, arr.shape[axis]) if i == axis else slice(None) for i in range(arr.ndim)]
        forward = (-25 * s0[tuple(sl)] + 48 * s1[tuple(sl)] - 36 * s2[tuple(sl)]
                   + 16 * s3[tuple(sl)] - 3 * s4[tuple(sl)]) / (12 * dx)
        return forward

    def grad_axis_avg(arr, axis):
        central = grad_axis_central(arr, axis)
        forward = grad_axis_forward(arr, axis)
        return 0.5 * (central + forward)

    grad_x = grad_axis_avg(Q, axis=0)
    grad_y = grad_axis_avg(Q, axis=1)
    grad_z = grad_axis_avg(Q, axis=2)

    grad_Q = jnp.stack([grad_x, grad_y, grad_z], axis=-1)
    return grad_Q

def compute_gradient_Q_3D_fourier_padded(Q, dx, pad=8):
    """
    Compute ∂_k Q_ij using Fourier differentiation with zero-padding.

    Parameters:
        Q: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3)
        dx: float, spatial resolution (assumes uniform)
        pad: int, padding size for each axis

    Returns:
        grad_Q: jnp.ndarray of shape (Nx, Ny, Nz, 3, 3, 3)
                grad_Q[..., i, j, k] = ∂_k Q_ij
    """
    Nx, Ny, Nz, _, _ = Q.shape
    padded_shape = (Nx + 2 * pad, Ny + 2 * pad, Nz + 2 * pad)

    # FFT frequencies
    kx = jnp.fft.fftfreq(padded_shape[0], dx) * 2 * jnp.pi
    ky = jnp.fft.fftfreq(padded_shape[1], dx) * 2 * jnp.pi
    kz = jnp.fft.fftfreq(padded_shape[2], dx) * 2 * jnp.pi
    KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')

    K = jnp.stack([KX, KY, KZ], axis=-1)  # shape: (Nx_pad, Ny_pad, Nz_pad, 3)

    # Compute gradients for each Q_ij component
    grad_Q = jnp.zeros((Nx, Ny, Nz, 3, 3, 3))  # shape: (Nx, Ny, Nz, i, j, ∂_k)
    for i in range(3):
        for j in range(3):
            # Pad Q_ij and compute FFT
            Qij = Q[..., i, j]
            Qij_padded = jnp.pad(Qij, [(pad, pad), (pad, pad), (pad, pad)], mode='constant')
            Qk = fftn(Qij_padded)

            # Compute gradient in Fourier space: ∂_k Q_ij ↔ i k_k Q_ij_k
            grad_k = jnp.imag(ifftn(Qk[..., jnp.newaxis] * K))  # (Nx_pad, Ny_pad, Nz_pad, 3)

            # Crop back to original shape
            grad_Qij = grad_k[pad:pad+Nx, pad:pad+Ny, pad:pad+Nz, :]  # (Nx, Ny, Nz, 3)

            grad_Q = grad_Q.at[..., i, j, :].set(grad_Qij)

    return grad_Q

def compute_nabla_Q_squared_jax(Q, dx):
    grad_Q = compute_gradient_Q_3D_jax_4th(Q, dx)
    #grad_Q = compute_gradient_Q_3D_jax_4th_avg(Q, dx)
    #grad_Q = compute_gradient_Q_3D_fourier_padded(Q, dx, pad=8)
    # sum over i,j,k of (∂_k Q_ij)^2
    return jnp.einsum('...ijk,...ijk->...', grad_Q, grad_Q)

# -------------- Energy functions --------------

def energy_density_bulk_3D(rho, Q, params):
    """
    Compute bulk energy density for 3D smectic-A liquid crystal.

    Inputs:
    - rho: (Nx, Ny, Nz), scalar density field
    - Q: (Nx, Ny, Nz, 3, 3), symmetric traceless tensor field
    - params: object with attributes dx, a, b, c, q, B, K, l

    Returns:
    - f_total: (Nx, Ny, Nz), total energy density at each point
    """
    dx = params.dx
    a, b, c = params.a, params.b, params.c
    q, B, K = params.q, params.B, params.K
    l = params.l

    # Phase free energy: scalar rho
    f_phase = a / 2 * rho**2 + b / 3 * rho**3 + c / 4 * rho**4  # (Nx, Ny, Nz)

    # Hessian ∂i∂j rho: shape (Nx, Ny, Nz, 3, 3)
    D2_rho = hessian_3D_4th_order(rho, dx)
    #D2_rho = hessian_3D_4th_order_avg(rho, dx)
    #D2_rho = hessian_3D_fourier_padded(rho, dx, pad=8)

    # Smectic coupling: update Q with rho
    Q_updated = update_Q_with_rho_jax(Q, rho)  # (Nx, Ny, Nz, 3, 3)

    # T_ij = ∂i∂j rho + q^2 * Q_ij
    T = D2_rho + q**2 * Q_updated  # (Nx, Ny, Nz, 3, 3)

    # T_ij * T_ij contraction
    T_squared = jnp.einsum('...ij,...ij->...', T, T)  # (Nx, Ny, Nz)

    # Gradient term for Q
    DQ_squared = compute_nabla_Q_squared_jax(Q, dx)  # (Nx, Ny, Nz)

    f_smectic = B * T_squared + K / 2 * DQ_squared

    # Nematic energy (Landau-de Gennes)
    tr_Q2 = jnp.einsum('...ij,...ji->...', Q, Q)  # Tr(Q^2)
    QQ = jnp.einsum('...ij,...jk->...ik', Q, Q)
    tr_Q3 = jnp.einsum('...ij,...ji->...', QQ, Q)  # Tr(Q^3)

    f_nematic = l * (-0.5 * tr_Q2 - (1/3) * tr_Q3 + 0.5 * tr_Q2**2)

    return f_phase + f_smectic + f_nematic  # (Nx, Ny, Nz)


def anchoring_energy_3D_mixed(Q, params):
    """
    Compute surface anchoring energy in 3D with specified mixed boundary conditions.

    Inputs:
    - Q: (Nx, Ny, Nz, 3, 3) tensor field
    - params: object with attributes W, S0

    Output:
    - f_anch: (Nx, Ny, Nz) energy density with anchoring contributions
    """
    W = params.W
    S0 = params.S0

    Nx, Ny, Nz = Q.shape[:3]
    f_anch = jnp.zeros((Nx, Ny, Nz))
    '''
    # --- z = 0 surface: director = y
    Q0_z0 = Q0([0, 1, 0], S0)
    diff_z0 = Q[:, :, 0] - Q0_z0
    f_anch = f_anch.at[:, :, 0].add(0.5 * W * jnp.sum(diff_z0**2, axis=(-2, -1)))

    # --- z = Nz - 1 surface: director = x
    Q0_zN = Q0([1, 0, 0], S0)
    diff_zN = Q[:, :, -1] - Q0_zN
    f_anch = f_anch.at[:, :, -1].add(0.5 * W * jnp.sum(diff_zN**2, axis=(-2, -1)))
    '''
    # --- x = 0 surface: director = (1, 1, 0)/√2
    n_x0 = jnp.array([1.0, 1.0, 0.0]) / jnp.sqrt(2)
    Q0_x0 = Q0(n_x0, S0)
    diff_x0 = Q[0, :, :] - Q0_x0
    f_anch = f_anch.at[0, :, :].add(0.5 * W * jnp.sum(diff_x0**2, axis=(-2, -1)))

    # --- x = Nx - 1 surface: director = (-1, 1, 0)/√2
    n_xN = jnp.array([-1.0, 1.0, 0.0]) / jnp.sqrt(2)
    Q0_xN = Q0(n_xN, S0)
    diff_xN = Q[-1, :, :] - Q0_xN
    f_anch = f_anch.at[-1, :, :].add(0.5 * W * jnp.sum(diff_xN**2, axis=(-2, -1)))
   
    # --- y surfaces: no anchoring

    return f_anch



def total_free_energy_3D(fields, params):
    """
    Calculate total free energy = bulk energy + surface anchoring energy in 3D.

    Parameters:
        fields: jnp.ndarray, shape (Nx, Ny, Nz, 6) where the last dim is
                [rho, Qxx, Qyy, Qxy, Qyz, Qzx]
        params: object with attributes dx, and all energy coefficients

    Returns:
        total_energy: scalar
    """
    dx = params.dx

    # Unpack fields
    rho = fields[..., 0]
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    Nx, Ny, Nz = rho.shape

    # Reconstruct full symmetric, traceless Q tensor (3x3)
    Q = jnp.zeros((Nx, Ny, Nz, 3, 3))
    Q = Q.at[..., 0, 0].set(Qxx)
    Q = Q.at[..., 1, 1].set(Qyy)
    Q = Q.at[..., 2, 2].set(-Qxx - Qyy)  # enforce tracelessness

    Q = Q.at[..., 0, 1].set(Qxy)
    Q = Q.at[..., 1, 0].set(Qxy)

    Q = Q.at[..., 1, 2].set(Qyz)
    Q = Q.at[..., 2, 1].set(Qyz)

    Q = Q.at[..., 2, 0].set(Qzx)
    Q = Q.at[..., 0, 2].set(Qzx)

    # Bulk energy density over volume
    f_bulk = energy_density_bulk_3D(rho, Q, params)  # (Nx, Ny, Nz)

    # Anchoring energy at boundary surfaces
    f_anch = anchoring_energy_3D_mixed(Q, params)  # (Nx, Ny, Nz)

    # Total energies via integration
    E_bulk = jnp.sum(f_bulk) * dx**3

    E_anch = (
        jnp.sum(f_anch[:, :, 0]) +     # z = 0
        jnp.sum(f_anch[:, :, -1]) +    # z = Nz - 1
        jnp.sum(f_anch[0, :, :]) +     # x = 0
        jnp.sum(f_anch[-1, :, :])      # x = Nx - 1
        # no anchoring on y-surfaces
    ) * dx**2

    return E_bulk + E_anch



def compute_director_field_3D(fields):
    """
    Compute the director field from a 3D Q tensor field.

    Parameters:
        fields: jnp.ndarray, shape (Nx, Ny, Nz, 6)
                components: [rho, Qxx, Qyy, Qxy, Qyz, Qzx]

    Returns:
        n_field: jnp.ndarray, shape (Nx, Ny, Nz, 3), unit director vectors
    """
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    Nx, Ny, Nz = Qxx.shape

    # Reconstruct traceless symmetric Q tensor (Nx, Ny, Nz, 3, 3)
    Q = jnp.zeros((Nx, Ny, Nz, 3, 3))
    Q = Q.at[..., 0, 0].set(Qxx)
    Q = Q.at[..., 1, 1].set(Qyy)
    Q = Q.at[..., 2, 2].set(-Qxx - Qyy)  # enforce tracelessness

    Q = Q.at[..., 0, 1].set(Qxy)
    Q = Q.at[..., 1, 0].set(Qxy)

    Q = Q.at[..., 1, 2].set(Qyz)
    Q = Q.at[..., 2, 1].set(Qyz)

    Q = Q.at[..., 2, 0].set(Qzx)
    Q = Q.at[..., 0, 2].set(Qzx)

    # Eigen-decomposition function: returns eigenvector with largest eigenvalue
    def get_n(Qij):
        # Run on CPU to avoid GPU fallback issues in JAX
        with jax.default_device(jax.devices("cpu")[0]):
            vals, vecs = jnp.linalg.eigh(Qij)
        return vecs[:, -1]  # eigenvector of max eigenvalue

    # Vectorize over 3D grid
    get_n_vmap = jax.vmap(jax.vmap(jax.vmap(get_n, in_axes=0), in_axes=0), in_axes=0)
    n_field = get_n_vmap(Q)  # shape (Nx, Ny, Nz, 3)

    return n_field

def minimization_protocol_3D(flat_init, shape, params, steps):
    """
    Minimizes the total free energy in 3D using Optax Adam optimizer.

    Args:
        flat_init: 1D jnp.ndarray, flattened initial fields array
        shape: tuple, (Nx, Ny, Nz, 6) shape of the fields
        params: parameter object containing all needed constants and dx
        steps: int, number of optimization steps

    Returns:
        fields: jnp.ndarray with shape `shape` after minimization
    """

    @partial(jax.jit, static_argnums=(1,))
    def loss_fn(flat_fields, shape):
        fields = flat_fields.reshape(shape)
        return total_free_energy_3D(fields, params)  # use your 3D total energy function

    grad_fn = jax.jit(jax.grad(loss_fn))

    optimizer = optax.adam(learning_rate=1e-2)
    opt_state = optimizer.init(flat_init)

    @jax.jit
    def update(opt_state, flat_fields):
        loss, grads = jax.value_and_grad(loss_fn)(flat_fields, shape)
        updates, opt_state = optimizer.update(grads, opt_state)
        flat_fields = optax.apply_updates(flat_fields, updates)

        # enforce zero mean for rho field
        fields = flat_fields.reshape(shape)
        rho = fields[..., 0]
        rho -= jnp.mean(rho)
        fields = fields.at[..., 0].set(rho)
        flat_fields = fields.ravel()

        return flat_fields, opt_state, loss

    flat_fields = flat_init
    for step in range(steps):
        flat_fields, opt_state, loss = update(opt_state, flat_fields)
        # Optionally print progress every n steps
        # if step % 50 == 0:
        #     print(f"Step {step}, Loss: {loss:.6f}")

    fields = flat_fields.reshape(shape)
    return fields

def init_director_3D_x_split_random_rho(shape, S0, key, rho_mean=0.0, rho_std=0.1):
    """
    Initialize 3D fields:
    - rho: Gaussian random with zero mean
    - Q tensor: split along x with random z-component in director
    
    Args:
        shape: (Nx, Ny, Nz, 6) for [rho, Qxx, Qyy, Qxy, Qyz, Qzx]
        S0: scalar order parameter
        key: jax.random.PRNGKey
        rho_mean: mean of rho noise
        rho_std: std dev of rho noise
    
    Returns:
        fields: jnp.ndarray, shape (Nx, Ny, Nz, 6)
    """
    Nx, Ny, Nz, n_fields = shape
    assert n_fields == 6, "Expected 6 fields: [rho, Qxx, Qyy, Qxy, Qyz, Qzx]"

    # Random rho noise with zero mean
    rho = rho_std * jax.random.normal(key, (Nx, Ny, Nz)) + rho_mean
    rho -= jnp.mean(rho)

    # Split key for random z-components
    key_z, key_left_right = jax.random.split(key)

    # Random z-component for all sites
    nz_random = jax.random.normal(key_z, (Nx, Ny, Nz))

    # Prepare base xy components for each half
    mask_left = jnp.arange(Nx)[:, None, None] < Nx // 2
    mask_left = jnp.broadcast_to(mask_left, (Nx, Ny, Nz))

    nx = jnp.where(mask_left, 1.0, -1.0)
    ny = jnp.ones((Nx, Ny, Nz))

    # Stack and normalize director vectors
    n = jnp.stack([nx, ny, nz_random], axis=-1)
    n_norm = jnp.linalg.norm(n, axis=-1, keepdims=True)
    n_unit = n / n_norm

    # Construct Q tensor using Q0(n, S0) vectorized
    def Q0_vectorized(n):
        n_i = n[..., :, None]  # shape (..., 3, 1)
        n_j = n[..., None, :]  # shape (..., 1, 3)
        identity = jnp.eye(3)
        return S0 * (jnp.matmul(n_i, n_j) - identity / 3)

    Q = Q0_vectorized(n_unit)  # shape (Nx, Ny, Nz, 3, 3)

    # Extract symmetric traceless components
    Qxx = Q[..., 0, 0]
    Qyy = Q[..., 1, 1]
    Qxy = Q[..., 0, 1]
    Qyz = Q[..., 1, 2]
    Qzx = Q[..., 2, 0]

    # Combine into field array
    fields = jnp.stack([rho, Qxx, Qyy, Qxy, Qyz, Qzx], axis=-1)

    return fields


def plot_and_save_all_3D_nocolor(fields, params, spacing=4, rod_length=0.8, alpha_scale=0.6):
    rho = np.array(fields[..., 0])
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    # Construct full Q tensor
    Q = np.zeros(fields.shape[:-1] + (3, 3))
    Q[..., 0, 0] = Qxx
    Q[..., 1, 1] = Qyy
    Q[..., 0, 1] = Qxy
    Q[..., 1, 0] = Qxy
    Q[..., 1, 2] = Qyz
    Q[..., 2, 1] = Qyz
    Q[..., 2, 0] = Qzx
    Q[..., 0, 2] = Qzx
    Q[..., 2, 2] = -Qxx - Qyy  # traceless

    # Compute energy density
    energy_density = np.array(energy_density_bulk_3D(rho, Q, params))

    # Compute director field (principal eigenvector of Q)
    Nx, Ny, Nz = rho.shape
    n_field = np.zeros((Nx, Ny, Nz, 3))

    def get_n(Qij):
        vals, vecs = np.linalg.eigh(Qij)
        return vecs[:, -1]  # principal eigenvector

    # Step 1: compute raw eigenvectors
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                n_field[i, j, k] = get_n(Q[i, j, k])
    
    # Step 2: enforce local sign continuity
    # We'll scan through and flip signs if there's a sudden inversion
    def enforce_sign_continuity(n_field):
        n = np.copy(n_field)
        for axis in range(3):  # x, y, z
            for i in range(1, n.shape[axis]):
                slicer_prev = [slice(None)] * 3
                slicer_curr = [slice(None)] * 3
                slicer_prev[axis] = i - 1
                slicer_curr[axis] = i
    
                n_prev = n[tuple(slicer_prev)]
                n_curr = n[tuple(slicer_curr)]
    
                # Flip signs where dot product is negative
                dot = np.sum(n_prev * n_curr, axis=-1)
                mask = dot < 0
                n[tuple(slicer_curr)] = np.where(mask[..., None], -n_curr, n_curr)
        return n
    
    n_field = enforce_sign_continuity(n_field)

    # Normalize for alpha blending
    rho_norm = (rho - rho.min()) / (rho.max() - rho.min() + 1e-12)
    energy_norm = (energy_density - energy_density.min()) / (energy_density.max() - energy_density.min() + 1e-12)

    # Sampling grid for director field
    X, Y, Z = np.meshgrid(np.arange(0, Nx, spacing),
                          np.arange(0, Ny, spacing),
                          np.arange(0, Nz, spacing),
                          indexing='ij')
    n_sample = n_field[::spacing, ::spacing, ::spacing]
    n_unit = n_sample / (np.linalg.norm(n_sample, axis=-1, keepdims=True) + 1e-12)

    # Create 3D figure
    fig = plt.figure(figsize=(18, 6))

    # Subplot 1: 3D scatter plot of rho
    ax1 = fig.add_subplot(131, projection='3d')
    pts = np.argwhere(rho_norm > 0.05)
    val = rho_norm[tuple(pts.T)]
    sc1 = ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                      c=val, cmap='viridis', alpha=val * alpha_scale, s=4)
    ax1.set_title('Density Field (3D)')
    ax1.set_box_aspect([Nx, Ny, Nz])
    fig.colorbar(sc1, ax=ax1, shrink=0.6)

    # Subplot 2: Director field
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.quiver(X, Y, Z,
               n_unit[..., 0], n_unit[..., 1], n_unit[..., 2],
               length=rod_length, normalize=True, linewidth=0.8, color='blue')
    ax2.set_title('Director Field (3D)')
    ax2.set_box_aspect([Nx, Ny, Nz])

    # Subplot 3: 3D scatter plot of energy density
    ax3 = fig.add_subplot(133, projection='3d')
    pts_e = np.argwhere(energy_norm > 0.05)
    val_e = energy_norm[tuple(pts_e.T)]
    sc3 = ax3.scatter(pts_e[:, 0], pts_e[:, 1], pts_e[:, 2],
                      c=val_e, cmap='inferno', alpha=val_e * alpha_scale, s=4)
    ax3.set_title('Energy Density (3D)')
    ax3.set_box_aspect([Nx, Ny, Nz])
    fig.colorbar(sc3, ax=ax3, shrink=0.6)

    plt.tight_layout()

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

def plot_and_save_all_3D(fields, params, spacing=4, rod_length=0.8, alpha_scale=0.6):
    
    rho = np.array(fields[..., 0])
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    # Construct full Q tensor
    Q = np.zeros(fields.shape[:-1] + (3, 3))
    Q[..., 0, 0] = Qxx
    Q[..., 1, 1] = Qyy
    Q[..., 0, 1] = Qxy
    Q[..., 1, 0] = Qxy
    Q[..., 1, 2] = Qyz
    Q[..., 2, 1] = Qyz
    Q[..., 2, 0] = Qzx
    Q[..., 0, 2] = Qzx
    Q[..., 2, 2] = -Qxx - Qyy  # traceless

    # Compute energy density
    energy_density = np.array(energy_density_bulk_3D(rho, Q, params))

    # Compute director field (principal eigenvector of Q)
    Nx, Ny, Nz = rho.shape
    n_field = np.zeros((Nx, Ny, Nz, 3))

    def get_n(Qij):
        vals, vecs = np.linalg.eigh(Qij)
        return vecs[:, -1]  # principal eigenvector

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                n_field[i, j, k] = get_n(Q[i, j, k])

    # Normalize for alpha blending
    rho_norm = (rho - rho.min()) / (rho.max() - rho.min() + 1e-12)
    energy_norm = (energy_density - energy_density.min()) / (energy_density.max() - energy_density.min() + 1e-12)

    # Sample grid and director field
    X, Y, Z = np.meshgrid(np.arange(0, Nx, spacing),
                          np.arange(0, Ny, spacing),
                          np.arange(0, Nz, spacing),
                          indexing='ij')
    Xf = X.flatten()
    Yf = Y.flatten()
    Zf = Z.flatten()
    n_sample = n_field[::spacing, ::spacing, ::spacing]
    n_unit = n_sample / (np.linalg.norm(n_sample, axis=-1, keepdims=True) + 1e-12)

    # Director rods
    segs = []
    colors = []
    for xi, yi, zi, ni in zip(Xf, Yf, Zf, n_unit.reshape(-1, 3)):
        start = np.array([xi, yi, zi]) - 0.5 * rod_length * ni
        end = np.array([xi, yi, zi]) + 0.5 * rod_length * ni
        segs.append([start, end])
        colors.append(ni[2])  # nz component

    norm = plt.Normalize(vmin=-1, vmax=1)
    cmap = plt.cm.coolwarm
    lc = Line3DCollection(segs, colors=cmap(norm(colors)), linewidths=0.8)

    # Create 3D figure
    fig = plt.figure(figsize=(18, 6))

    # Subplot 1: Density field
    ax1 = fig.add_subplot(131, projection='3d')
    pts = np.argwhere(rho_norm > 0.05)
    val = rho_norm[tuple(pts.T)]
    sc1 = ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                      c=val, cmap='viridis', alpha=val * alpha_scale, s=4)
    ax1.set_title('Density Field (3D)')
    ax1.set_box_aspect([Nx, Ny, Nz])
    fig.colorbar(sc1, ax=ax1, shrink=0.6)

    # Subplot 2: Director field with n_z coloring
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.add_collection3d(lc)
    ax2.set_xlim(0, Nx)
    ax2.set_ylim(0, Ny)
    ax2.set_zlim(0, Nz)
    ax2.set_title('Director Field (3D, color = n_z)')
    ax2.set_box_aspect([Nx, Ny, Nz])
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(mappable, ax=ax2, shrink=0.6, label='n_z')

    # Subplot 3: Energy density
    ax3 = fig.add_subplot(133, projection='3d')
    pts_e = np.argwhere(energy_norm > 0.05)
    val_e = energy_norm[tuple(pts_e.T)]
    sc3 = ax3.scatter(pts_e[:, 0], pts_e[:, 1], pts_e[:, 2],
                      c=val_e, cmap='inferno', alpha=val_e * alpha_scale, s=4)
    ax3.set_title('Energy Density (3D)')
    ax3.set_box_aspect([Nx, Ny, Nz])
    fig.colorbar(sc3, ax=ax3, shrink=0.6)

    plt.tight_layout()

    # Save plot
    os.makedirs("./images", exist_ok=True)
    filename = f"rho_director_a{params.a:.3f}_c{params.c:.3f}_q{params.q:.3f}_B{params.B:.4f}_K{params.K:.3f}_l{params.l:.3f}_W{params.W:.3f}.png"
    plt.savefig('./images/' + filename, dpi=300)
    print(f"Saved figure to {filename}")
    plt.close()

def plot_energy_density_3D(fields, params, alpha_scale=0.6, threshold=0.05, s=4, save_dir="./images"):
    """
    Plot and save a 3D scatter plot of the energy density field from the input fields.

    Parameters:
        fields (np.ndarray): shape (Nx, Ny, Nz, 6+), fields[..., 0] is rho, fields[..., 1:6] are Q components
        params: object with parameters for energy density computation
        alpha_scale (float): scaling factor for transparency
        threshold (float): minimum normalized energy to display
        s (int): marker size
        save_dir (str): directory to save the plot
    """
    os.makedirs(save_dir, exist_ok=True)

    rho = np.array(fields[..., 0])
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    # Construct full Q tensor
    Q = np.zeros(fields.shape[:-1] + (3, 3))
    Q[..., 0, 0] = Qxx
    Q[..., 1, 1] = Qyy
    Q[..., 0, 1] = Qxy
    Q[..., 1, 0] = Qxy
    Q[..., 1, 2] = Qyz
    Q[..., 2, 1] = Qyz
    Q[..., 2, 0] = Qzx
    Q[..., 0, 2] = Qzx
    Q[..., 2, 2] = -Qxx - Qyy  # traceless condition

    # Compute energy density
    energy_density = np.array(energy_density_bulk_3D(rho, Q, params))

    # Normalize energy for colormap and alpha
    energy_norm = (energy_density - energy_density.min()) / (energy_density.max() - energy_density.min() + 1e-12)

    # Mask low values
    pts = np.argwhere(energy_norm > threshold)
    val = energy_norm[tuple(pts.T)]

    Nx, Ny, Nz = rho.shape

    # Plot
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                    c=val, cmap='inferno', alpha=alpha_scale * val, s=s)

    ax.set_title("3D Energy Density")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([Nx, Ny, Nz])
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6)
    cbar.set_label("Normalized Energy Density")

    # Save
    fname = f"energy3D_a{params.a:.3f}_c{params.c:.3f}_q{params.q:.3f}_B{params.B:.4f}_K{params.K:.3f}_l{params.l:.3f}_W{params.W:.3f}.png"
    filepath = os.path.join(save_dir, fname)
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved 3D energy density figure to {filepath}")


def save_3D_rho_snapshots_matplotlib(fields, threshold=0.05, marker_size=2, outdir="./images/rho_views_matplotlib"):
    """
    Save 20 static 3D scatter plots of rho field from varying azimuth angles using matplotlib.

    Parameters:
        fields (np.ndarray): shape (Nx, Ny, Nz, n_fields), where rho = fields[..., 0]
        threshold (float): normalized rho threshold to filter low values
        marker_size (float): scatter marker size
        outdir (str): directory to save image files
    """
    os.makedirs(outdir, exist_ok=True)

    rho = np.array(fields[..., 0])
    Nx, Ny, Nz = rho.shape

    rho_norm = (rho - rho.min()) / (rho.max() - rho.min() + 1e-12)
    mask = rho_norm > threshold
    x, y, z = np.nonzero(mask)
    c = rho_norm[mask]

    for i in range(20):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        sc = ax.scatter(x, y, z, c=c, cmap='viridis', s=marker_size, alpha=0.6)

        ax.set_xlim(0, Nx)
        ax.set_ylim(0, Ny)
        ax.set_zlim(0, Nz)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'ρ Field View {i+1}/20')

        ax.view_init(elev=30, azim=i * 18)  # Vary azimuth angle

        cbar = plt.colorbar(sc, shrink=0.6, pad=0.1)
        cbar.set_label('Normalized ρ')

        filename = os.path.join(outdir, f"rho_3D_view_{i:02d}.png")
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f"Saved {filename}")


def plot_and_save_all_slice(fields, params, rod_length=0.8, alpha_scale=0.6):
    rho = np.array(fields[..., 0])
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    # Construct full Q tensor
    Q = np.zeros(fields.shape[:-1] + (3, 3))
    Q[..., 0, 0] = Qxx
    Q[..., 1, 1] = Qyy
    Q[..., 0, 1] = Qxy
    Q[..., 1, 0] = Qxy
    Q[..., 1, 2] = Qyz
    Q[..., 2, 1] = Qyz
    Q[..., 2, 0] = Qzx
    Q[..., 0, 2] = Qzx
    Q[..., 2, 2] = -Qxx - Qyy  # traceless

    # Compute energy density
    energy_density = np.array(energy_density_bulk_3D(rho, Q, params))

    # Compute director field (principal eigenvector of Q)
    Nx, Ny, Nz = rho.shape
    n_field = np.zeros((Nx, Ny, Nz, 3))

    def get_n(Qij):
        vals, vecs = np.linalg.eigh(Qij)
        return vecs[:, -1]  # principal eigenvector

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                n_field[i, j, k] = get_n(Q[i, j, k])

    # Normalize fields
    rho_norm = (rho - rho.min()) / (rho.max() - rho.min() + 1e-12)
    energy_norm = (energy_density - energy_density.min()) / (energy_density.max() - energy_density.min() + 1e-12)

    # Extract middle z-slice
    z_mid = Nz // 2
    rho_slice = rho_norm[:, :, z_mid]
    energy_slice = energy_norm[:, :, z_mid]
    n_slice = n_field[:, :, z_mid]
    n_unit = n_slice / (np.linalg.norm(n_slice, axis=-1, keepdims=True) + 1e-12)

    # Create meshgrid for 2D slice
    X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing='ij')

    # Compute in-plane angle θ mod π for color
    theta = np.arctan2(n_unit[..., 1], n_unit[..., 0]) % np.pi
    theta_norm = theta / np.pi  # normalize to [0, 1]

    # Prepare director rod segments
    half_len = rod_length / 2
    x0 = X - half_len * n_unit[..., 0]
    y0 = Y - half_len * n_unit[..., 1]
    x1 = X + half_len * n_unit[..., 0]
    y1 = Y + half_len * n_unit[..., 1]
    segs = np.stack([np.stack([x0, y0], axis=-1), np.stack([x1, y1], axis=-1)], axis=2).reshape(-1, 2, 2)
    colors = theta_norm.flatten()

    # Plot figure
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # Subplot 1: Density
    im0 = axs[0].imshow(rho_slice.T, origin='lower', cmap='viridis', alpha=rho_slice.T * alpha_scale)
    axs[0].set_title('Density Field (z = midplane)')
    plt.colorbar(im0, ax=axs[0], shrink=0.8)

    # Subplot 2: Director field with in-plane angle color
    cmap = cm.hsv
    norm = mcolors.Normalize(0, 1)
    lc = LineCollection(segs, colors=cmap(norm(colors)), linewidths=0.8)
    axs[1].add_collection(lc)
    axs[1].set_xlim(0, Nx)
    axs[1].set_ylim(0, Ny)
    axs[1].set_aspect('equal')
    axs[1].set_title('Director Field (θ mod π)')
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=axs[1], shrink=0.8, label='θ / π')

    # Subplot 3: Energy density
    im2 = axs[2].imshow(energy_slice.T, origin='lower', cmap='inferno', alpha=energy_slice.T * alpha_scale)
    axs[2].set_title('Energy Density (z = midplane)')
    plt.colorbar(im2, ax=axs[2], shrink=0.8)

    plt.tight_layout()

    # Save figure
    dx_val = params.dx
    a_val = params.a
    c_val = params.c
    q_val = params.q
    B_val = params.B
    K_val = params.K
    l_val = params.l
    W_val = params.W
    filename = f"midplane_a{a_val:.3f}_c{c_val:.3f}_q{q_val:.3f}_B{B_val:.4f}_K{K_val:.3f}_l{l_val:.3f}_W{W_val:.3f}.png"
    plt.savefig('./images/' + filename, dpi=300)
    print(f"Saved figure to {filename}")
    plt.close()

def plot_and_save_x_slice(fields, params, rod_length=0.8, alpha_scale=0.6):
    rho = np.array(fields[..., 0])
    Qxx = fields[..., 1]
    Qyy = fields[..., 2]
    Qxy = fields[..., 3]
    Qyz = fields[..., 4]
    Qzx = fields[..., 5]

    # Construct full Q tensor
    Q = np.zeros(fields.shape[:-1] + (3, 3))
    Q[..., 0, 0] = Qxx
    Q[..., 1, 1] = Qyy
    Q[..., 0, 1] = Qxy
    Q[..., 1, 0] = Qxy
    Q[..., 1, 2] = Qyz
    Q[..., 2, 1] = Qyz
    Q[..., 2, 0] = Qzx
    Q[..., 0, 2] = Qzx
    Q[..., 2, 2] = -Qxx - Qyy  # traceless

    # Compute energy density
    energy_density = np.array(energy_density_bulk_3D(rho, Q, params))

    # Compute director field (principal eigenvector)
    Nx, Ny, Nz = rho.shape
    n_field = np.zeros((Nx, Ny, Nz, 3))

    def get_n(Qij):
        vals, vecs = np.linalg.eigh(Qij)
        return vecs[:, -1]  # principal eigenvector

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                n_field[i, j, k] = get_n(Q[i, j, k])

    # Normalize fields
    rho_norm = (rho - rho.min()) / (rho.max() - rho.min() + 1e-12)
    energy_norm = (energy_density - energy_density.min()) / (energy_density.max() - energy_density.min() + 1e-12)

    # Extract x-slice
    x_mid = Nx // 2
    rho_slice = rho_norm[x_mid, :, :]
    energy_slice = energy_norm[x_mid, :, :]
    n_slice = n_field[x_mid, :, :]
    n_unit = n_slice / (np.linalg.norm(n_slice, axis=-1, keepdims=True) + 1e-12)

    # Meshgrid for 2D slice
    Y, Z = np.meshgrid(np.arange(Ny), np.arange(Nz), indexing='ij')

    # In-plane angle θ mod π
    theta = np.arctan2(n_unit[..., 2], n_unit[..., 1]) % np.pi
    theta_norm = theta / np.pi

    # Rod segments
    half_len = rod_length / 2
    y0 = Y - half_len * n_unit[..., 1]
    z0 = Z - half_len * n_unit[..., 2]
    y1 = Y + half_len * n_unit[..., 1]
    z1 = Z + half_len * n_unit[..., 2]
    segs = np.stack([np.stack([y0, z0], axis=-1), np.stack([y1, z1], axis=-1)], axis=2).reshape(-1, 2, 2)
    colors = theta_norm.flatten()

    # Plotting
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # Subplot 1: Density
    im0 = axs[0].imshow(rho_slice.T, origin='lower', cmap='viridis', alpha=rho_slice.T * alpha_scale)
    axs[0].set_title('Density Field (x = midplane)')
    plt.colorbar(im0, ax=axs[0], shrink=0.8)

    # Subplot 2: Director field
    cmap = cm.hsv
    norm = mcolors.Normalize(0, 1)
    lc = LineCollection(segs, colors=cmap(norm(colors)), linewidths=0.8)
    axs[1].add_collection(lc)
    axs[1].set_xlim(0, Ny)
    axs[1].set_ylim(0, Nz)
    axs[1].set_aspect('equal')
    axs[1].set_title('Director Field (θ mod π)')
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=axs[1], shrink=0.8, label='θ / π')

    # Subplot 3: Energy density
    im2 = axs[2].imshow(energy_slice.T, origin='lower', cmap='inferno', alpha=energy_slice.T * alpha_scale)
    axs[2].set_title('Energy Density (x = midplane)')
    plt.colorbar(im2, ax=axs[2], shrink=0.8)

    plt.tight_layout()

    # Save figure
    filename = f"x_slice_a{params.a:.3f}_c{params.c:.3f}_q{params.q:.3f}_B{params.B:.4f}_K{params.K:.3f}_l{params.l:.3f}_W{params.W:.3f}.png"
    plt.savefig('./images/' + filename, dpi=300)
    print(f"Saved figure to {filename}")
    plt.close()