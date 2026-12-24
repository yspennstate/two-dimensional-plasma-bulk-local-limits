"""Metropolis sample of the plasma with V=(|x|^2+t|x|^4)/2 at inverse temperature beta.

Density  prod_{i<j}|x_i-x_j|^beta * exp(-beta*N*sum V(x_i)).  Writes 'x,y' rows.
Illustration only.
"""
import sys
import numpy as np

N, t, beta, sweeps, seed = 1500, 1.0, 1.0, 600, 11
rng = np.random.default_rng(seed)

# start from the equilibrium measure: mass inside radius r is r V'(r) = r^2 + 2 t r^4
u = rng.random(N)
r2 = (-1.0 + np.sqrt(1.0 + 8.0 * t * u)) / (4.0 * t)
th = 2 * np.pi * rng.random(N)
z = np.sqrt(r2) * np.exp(1j * th)


def V(w):
    a = w.real * w.real + w.imag * w.imag
    return 0.5 * (a + t * a * a)


acc = 0
for s in range(sweeps):
    for i in rng.permutation(N):
        rho = (2.0 + 8.0 * t * abs(z[i]) ** 2) / (2 * np.pi)
        step = 0.9 / np.sqrt(N * rho)
        new = z[i] + step * (rng.standard_normal() + 1j * rng.standard_normal())
        rho_new = (2.0 + 8.0 * t * abs(new) ** 2) / (2 * np.pi)
        step_new = 0.9 / np.sqrt(N * rho_new)
        d_old = z - z[i]
        d_new = z - new
        d_old[i] = 1.0
        d_new[i] = 1.0
        dlog = 0.5 * (np.log(d_new.real ** 2 + d_new.imag ** 2).sum()
                      - np.log(d_old.real ** 2 + d_old.imag ** 2).sum())
        move2 = abs(new - z[i]) ** 2
        lq = (np.log(step ** 2 / step_new ** 2)
              - move2 / (2 * step_new ** 2) + move2 / (2 * step ** 2))
        logp = beta * dlog - beta * N * (V(new) - V(z[i])) + lq
        if np.log(rng.random()) < logp:
            z[i] = new
            acc += 1

sys.stderr.write("acceptance %.3f max radius %.3f\n" % (acc / (N * sweeps), np.abs(z).max()))
for w in z:
    print("%.6f,%.6f" % (w.real, w.imag))
