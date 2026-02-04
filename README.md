# elasticity-parameter-inference

This repository contains recent experiments on **Bayesian parameter inference for elasticity problems with complicated, high-dimensional likelihoods**. Bayesian inference tends to struggle in the high-data limit because the likelihood function becomes *extremely* narrow. Even evaluating the likelihood exponential becomes troublesome: it is zero everywhere (in floating point), and only nonzero at the MAP. Any optimizer or stochastic sampling scheme (like MCMC) will need to take very careful steps not to overshoot the local posterior maximum.

I have the hypothesis that Bayesian inference is optimal in the low-data regime and deep learning is optimal in the high-data regime.

## The Physics Setup
We consider the 2D linear elasticity equations for the displacement field $u(x) \in \mathbb{R}^2$,

$$
-\nabla \cdot \sigma(u; \theta) = f \quad \text{in } \Omega,
$$

with appropriate boundary conditions. Here, $\theta$ denotes unknown material parameters (Young’s modulus and Poisson ratio), and the stress tensor is given by the linear constitutive law

$$
\sigma(u; \theta) = \mathcal{C}(\theta) : \varepsilon(u), 
\qquad 
\varepsilon(u) = \tfrac{1}{2}(\nabla u + \nabla u^\top).
$$

We assume access to noisy displacement measurements at fixed sensor locations $\{x_i\}_{i=1}^N$ (DIC measurements),

$$
y_i = u(x_i; \theta) + \eta_i, \qquad \eta_i \sim \mathcal{N}(0, \sigma^2 I),
$$

which induces the likelihood

$$
p(y \mid \theta) \propto 
\exp\!\left(
-\frac{1}{2\sigma^2} \sum_{i=1}^N \|u(x_i; \theta) - y_i\|^2
\right).
$$

Given a prior $p(\theta)$, we compute the **maximum a posteriori (MAP)** estimate

$$
\theta_{\mathrm{MAP}} 
= \arg\max_{\theta} \; \log p(y \mid \theta) + \log p(\theta),
$$

resulting in an optimization problem. The objective is minimized using **gradient-based optimization**. The Adam method does very well here! Gradients obtained through automatic differentiation of the forward solver (or a learned surrogate).

For a broader discussion of the philosophy behind this project — in particular why *more data is not always better* for scientific inverse problems — see the accompanying [blog post](https://hannesvdc.substack.com/p/why-more-data-isnt-always-better)


## Repository Structure

The repository is organized around the main components of the inverse problem pipeline:

```text
.
├── src/elasticity/      # PDE Model, MAP Estimator and Observer
├── scripts/             # Data generation and main MAP estimation routines (that call /src/elasticity/)
├── data/                # Self-explanatory
└── README.md
