# Mathematical Model and Numerical Method

## 1. Governing Partial Differential Equation

This simulator solves the **2D transient heat conduction equation** with an optional volumetric heat generation term:

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) + \frac{Q}{\rho c_p}$$

Where:
- $T(x, y, t)$: Temperature in kelvin ($\text{K}$)
- $t$: Time in seconds ($\text{s}$)
- $x, y$: Spatial coordinates in meters ($\text{m}$)
- $\alpha = \frac{k}{\rho c_p}$: Thermal diffusivity in $\text{m}^2/\text{s}$ (default simplified silicon at $300\text{ K}$: $8.8 \times 10^{-5}\text{ m}^2/\text{s}$)
- $Q(x, y)$: Volumetric heat generation in $\text{W}/\text{m}^3$
- $\rho$: Material density in $\text{kg}/\text{m}^3$ (default silicon: $2329.0\text{ kg}/\text{m}^3$)
- $c_p$: Specific heat capacity in $\text{J}/(\text{kg}\cdot\text{K})$ (default silicon: $700.0\text{ J}/(\text{kg}\cdot\text{K})$)

> **Scientific Scope Limitation**: This is a simplified homogeneous 2D continuum heat diffusion model. Real semiconductor devices involve 3D multilayer stacks (silicon substrate, oxide insulators, copper interconnects, packaging/heat spreaders), temperature-dependent $\alpha(T)$, convective/radiative cooling, and Joule heating coupled with carrier transport.

---

## 2. Explicit Finite-Difference Discretization (FTCS)

We discretize space onto an $N_x \times N_y$ uniform grid with cell spacings $\Delta x, \Delta y$ and time step $\Delta t$ (Forward-Time Central-Space, FTCS):

- **Forward difference in time**:
  $$\frac{\partial T}{\partial t} \approx \frac{T_{i,j}^{n+1} - T_{i,j}^n}{\Delta t}$$
- **Second-order central differences in space**:
  $$\frac{\partial^2 T}{\partial x^2} \approx \frac{T_{i+1,j}^n - 2T_{i,j}^n + T_{i-1,j}^n}{\Delta x^2}, \qquad \frac{\partial^2 T}{\partial y^2} \approx \frac{T_{i,j+1}^n - 2T_{i,j}^n + T_{i,j-1}^n}{\Delta y^2}$$

Substituting into the PDE and solving for $T_{i,j}^{n+1}$ gives the 5-point stencil update:

$$T_{i,j}^{n+1} = T_{i,j}^n + r_x \left(T_{i+1,j}^n - 2T_{i,j}^n + T_{i-1,j}^n\right) + r_y \left(T_{i,j+1}^n - 2T_{i,j}^n + T_{i,j-1}^n\right) + \frac{\Delta t \, Q_{i,j}}{\rho c_p}$$

where the dimensionless Fourier / diffusion numbers are:

$$r_x = \frac{\alpha \Delta t}{\Delta x^2}, \qquad r_y = \frac{\alpha \Delta t}{\Delta y^2}$$

### Memory Layout

The 2D field is stored in a contiguous 1D row-major array of length $N_x \times N_y$:

```cpp
size_t index = static_cast<size_t>(j) * nx + static_cast<size_t>(i);
```

---

## 3. Numerical Stability (CFL Condition)

Because FTCS is an **explicit** scheme, choosing $\Delta t$ too large causes unphysical oscillations that grow exponentially and diverge to $\pm\infty$.

By von Neumann stability analysis, the amplification factor satisfies $|G| \le 1$ across all spatial wave numbers if and only if:

$$r_x + r_y \le \frac{1}{2}$$

For equal grid spacing ($\Delta x = \Delta y$):

$$\frac{\alpha \Delta t}{\Delta x^2} \le \frac{1}{4}$$

Our simulator checks $r_x + r_y \le 0.5$ before running any CPU or GPU solver. If violated, it aborts with a diagnostic error reporting the exact maximum stable time step:

$$\Delta t_{\max} = \frac{0.5}{\alpha \left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)}$$

With our default parameters ($\alpha = 8.8\times 10^{-5}\text{ m}^2/\text{s}$, $\Delta x = \Delta y = 10^{-4}\text{ m}$, $\Delta t = 2\times 10^{-5}\text{ s}$):
$$r_x = r_y = 0.176 \implies r_x + r_y = 0.352 \le 0.5 \quad (\text{stable})$$

---

## 4. Initial and Boundary Conditions

### Initial Condition
- Domain initialized at a uniform background temperature $T_0$ (default $300.0\text{ K}$).
- Optional circular hotspot(s) centered at $(c_x, c_y)$ with radius $R$ cells set to $T_{\text{hot}}$ (default $380.0\text{ K}$, $R = 20$ cells on $256 \times 256$).

### Boundary Conditions
1. **Dirichlet (Fixed Temperature, default)**:
   Each of the four domain edges ($i = 0$, $i = N_x - 1$, $j = 0$, $j = N_y - 1$) holds a fixed prescribed temperature (default $300.0\text{ K}$). Only interior cells ($1 \le i \le N_x - 2, \, 1 \le j \le N_y - 2$) are updated by the stencil. Both ping-pong buffers are initialized with the boundary values so boundary cells stay exact on every step.
2. **Neumann (Insulated / Zero Heat Flux)**:
   $\frac{\partial T}{\partial n} = 0$ on all four boundaries. Implemented via clamped neighbor indices ($i_{\text{left}} = \max(i-1, 0)$, etc.), meaning zero diffusive flux crosses any outer cell face. When $Q = 0$, the discrete sum $\sum_{i,j} T_{i,j}$ is conserved to floating-point machine precision.

---

## 5. Temperature-Dependent Silicon Diffusivity $\alpha(T)$ (Optional Nonlinear Extension)

In real crystalline silicon above room temperature ($300\text{–}800\text{ K}$), phonon-phonon (Umklapp) scattering reduces thermal conductivity strongly as temperature rises:

$$\alpha(T) = \alpha_{\text{ref}} \left(\frac{T_{\text{ref}}}{T}\right)^{\gamma}$$

with default silicon parameters $T_{\text{ref}} = 300.0\text{ K}$ and $\gamma = 1.3$ (enabled via `--temp-dependent`, customizable with `--alpha-ref-temp` and `--alpha-exponent`).

Because $\alpha(T)$ varies in space whenever $T(x, y)$ varies, the governing equation must be written in **conservative divergence form**:

$$\frac{\partial T}{\partial t} = \nabla \cdot \big(\alpha(T)\nabla T\big) + \frac{Q}{\rho c_p}$$

We discretize this using face-averaged diffusivities between cell $(i,j)$ and its four neighbors:

$$\alpha_E = \frac{\alpha(T_{i,j}) + \alpha(T_{i+1,j})}{2}, \quad \alpha_W = \frac{\alpha(T_{i,j}) + \alpha(T_{i-1,j})}{2}, \quad \alpha_N = \frac{\alpha(T_{i,j}) + \alpha(T_{i,j+1})}{2}, \quad \alpha_S = \frac{\alpha(T_{i,j}) + \alpha(T_{i,j-1})}{2}$$

$$T_{i,j}^{n+1} = T_{i,j}^n + \frac{\Delta t}{\Delta x^2}\Big[\alpha_E (T_{i+1,j}^n - T_{i,j}^n) - \alpha_W (T_{i,j}^n - T_{i-1,j}^n)\Big] + \frac{\Delta t}{\Delta y^2}\Big[\alpha_N (T_{i,j+1}^n - T_{i,j}^n) - \alpha_S (T_{i,j}^n - T_{i,j-1}^n)\Big] + \frac{\Delta t \, Q_{i,j}}{\rho c_p}$$

Key properties of this formulation:
- **Exact reduction**: Setting $\gamma = 0$ reproduces the constant-$\alpha$ 5-point stencil to machine precision.
- **Exact discrete energy conservation**: Equal and opposite face fluxes telescope to zero across the domain under Neumann BCs.
- **Sharper hotspots**: Hot cells have lower $\alpha(T)$, trapping heat longer and retaining a higher, steeper peak than the linear constant-$\alpha$ model.
- **Worst-case CFL check**: Validation evaluates $\alpha_{\max} = \alpha_{\text{ref}} (T_{\text{ref}} / T_{\min})^{\gamma}$ at the coldest temperature $T_{\min}$ so cold regions cannot violate explicit stability.

