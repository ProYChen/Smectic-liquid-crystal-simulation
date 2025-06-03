# Smectic-liquid-crystal-simulation
Simulate smectic liquid crystal in terms of density fluctuation and director field based on Xia et al., PRL (2021) and Pevnyi et al., PRE (2014).

Developed under windows subsystem linux; Implement with jax and GPU (RTX 40650 Ti)

Fenicsx and associated packages are installed for finite element method, and, therefore, not needed for finite difference method.

Note the instability of finite difference when K is small compared with B.
