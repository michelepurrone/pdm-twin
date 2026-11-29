"""Stochastic degradation model of a machine component.

Health h goes from 1 (as new) to 0 (failure). Two sources of variability
are modelled separately, following the gamma process with random effects
of Lawless and Crowder (2004):

* unit-to-unit variability: every time the component is renewed, the new
  unit gets its own mean life  L_i = L * F,  where F is lognormal with mean 1
  and coefficient of variation ``unit_cv``. Some units are simply weaker
  than others, which is what makes fixed-interval maintenance inefficient;
* path variability: within a unit, wear accumulates as a gamma process. In
  an interval of operating time dt the health loss is

      delta ~ Gamma(shape = alpha * dt, scale = 1 / (alpha * L_i))

  so that E[delta] = dt / L_i. The parameter alpha sets how irregular the
  path is: for a gamma process CV(life | unit) ~ 1 / sqrt(alpha * L_i), so
  alpha = 1 / (path_cv^2 * L_i).

Gamma processes are a standard choice for monotone degradation because
increments are always non-negative and independent.
"""
from __future__ import annotations

import numpy as np


class GammaDegradation:
    def __init__(self, mean_life: float, unit_cv: float, path_cv: float,
                 rng: np.random.Generator):
        if mean_life <= 0 or unit_cv < 0 or path_cv <= 0:
            raise ValueError("mean_life and path_cv must be positive, unit_cv non-negative")
        self.mean_life = mean_life
        self.unit_cv = unit_cv
        self.path_cv = path_cv
        self.rng = rng
        self.renew()

    def _unit_life(self) -> float:
        if self.unit_cv == 0:
            return self.mean_life
        s2 = np.log(1 + self.unit_cv ** 2)
        return self.mean_life * float(self.rng.lognormal(-s2 / 2, np.sqrt(s2)))

    def renew(self) -> None:
        """Maintenance installs a new unit, with its own mean life."""
        self.health = 1.0
        self.unit_life = self._unit_life()
        self.alpha = 1.0 / (self.path_cv ** 2 * self.unit_life)

    def step(self, dt: float, rate_multiplier: float = 1.0) -> float:
        """Advance wear by dt minutes of operation and return the new health."""
        if dt <= 0:
            return self.health
        shape = self.alpha * dt
        scale = rate_multiplier / (self.alpha * self.unit_life)
        self.health = max(0.0, self.health - self.rng.gamma(shape, scale))
        return self.health

    @property
    def failed(self) -> bool:
        return self.health <= 0.0
