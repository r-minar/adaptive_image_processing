"""Sequential Monte Carlo (particle) filter.

Adapted from Howard, J. "pfilter - a basic Python particle filter"
(https://github.com/johnhw/pfilter); resampling helpers in turn
adapted from Labbe, R. (Kalman-and-Bayesian-Filters-in-Python, MIT
license).

A ParticleFilter holds N particles in an (N, D) numpy array and
walks them through the standard predict / weight / resample loop;
the problem-specific pieces (prior, dynamics, observation, weight)
are injected as functions, so nothing here is specific to robot
localization. Resampling fires when the normalized effective
sample size n_eff = 1 / (N * sum_i w_i^2) drops below
n_eff_threshold; an optional resample_proportion replaces a fixed
fraction of particles with fresh prior samples each step (useful
for kidnapped-robot scenarios).

After update(), self.mean_state / cov_state / map_state / n_eff /
weight_entropy / weight_informational_energy summarize the
posterior.
"""

import numpy as np


def make_heat_adjusted(sigma):
    """Return d -> exp(-d^2 / (2 sigma^2)) with sigma closed over."""
    def heat_distance(d):
        return np.exp(-(d ** 2) / (2.0 * sigma ** 2))

    return heat_distance


# Resampling helpers below are adapted from
# https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python
# (12-Particle-Filters.ipynb), originally by Roger Labbe, MIT
# license.
def systematic_resample(weights):
    """
    Low-variance systematic resampling.

    Places N positions on [0, 1) at an even grid with a single
    random offset shared across the grid, then picks particles via
    CDF inversion. A single shared offset (not one per sample)
    guarantees each particle gets at least floor(N * w_i) copies,
    which is what drives the "low-variance" label.
    """
    n = len(weights)
    positions = (np.arange(n) + np.random.uniform(0, 1)) / n
    return create_indices(positions, weights)


def stratified_resample(weights):
    """
    Stratified resampling.

    Like systematic_resample but with an independent uniform draw
    inside each of the N strata of [0, 1). Slightly higher variance
    than systematic but stronger anti-clumping guarantees at the
    cost of N random draws instead of one.
    """
    n = len(weights)
    positions = (np.random.uniform(0, 1, n) + np.arange(n)) / n
    return create_indices(positions, weights)


def residual_resample(weights):
    """
    Residual resampling: deterministic copies plus multinomial
    remainder.

    Step 1: give particle i exactly floor(N * w_i) copies.
    Step 2: fill the remaining slots by multinomial sampling from
            the fractional part of the weights.

    Lower variance than pure multinomial, higher than systematic.
    """
    n = len(weights)
    indices = np.zeros(n, np.uint32)
    # Take floor(N * w) copies of each weight.
    num_copies = (n * weights).astype(np.uint32)
    k = 0
    for i in range(n):
        for _ in range(num_copies[i]):
            indices[k] = i
            k += 1
    # Multinomial resample the residual to fill up the rest.
    residual = weights - num_copies  # fractional part
    residual /= np.sum(residual)
    cumsum = np.cumsum(residual)
    cumsum[-1] = 1
    indices[k:n] = np.searchsorted(cumsum,
                                   np.random.uniform(0, 1, n - k))
    return indices


def create_indices(positions, weights):
    """
    Invert the weight-CDF at each position in positions.

    Core of the systematic / stratified resamplers: given sorted
    positions on [0, 1), walk them against the cumulative-sum of
    weights in a single pass. O(N) and branch-light.
    """
    n = len(weights)
    indices = np.zeros(n, np.uint32)
    cumsum = np.cumsum(weights)
    i, j = 0, 0
    while i < n:
        if positions[i] < cumsum[j]:
            indices[i] = j
            i += 1
        else:
            j += 1

    return indices


# --- end rlabbe's resampling functions --------------------------


def multinomial_resample(weights):
    """
    Independent draws from weights.

    High variance; included for completeness. systematic_resample
    is almost always preferable because it avoids redundant draws
    of low-weight particles while still being O(N).
    """
    return np.random.choice(np.arange(len(weights)),
                            p=weights,
                            size=len(weights))


# Resample function from
# http://scipy-cookbook.readthedocs.io/items/ParticleFilter.html
def resample(weights):
    """
    Default resampler: single-offset systematic scheme.

    Semantically equivalent to systematic_resample but implemented
    explicitly here so sim.particle has a zero-external default.
    The filter uses this when resample_fn is not overridden.
    """
    n = len(weights)
    indices = []
    C = [0.0] + [np.sum(weights[: i + 1]) for i in range(n)]
    u0, j = np.random.random(), 0
    for u in [(u0 + i) / n for i in range(n)]:
        while u > C[j]:
            j += 1
        indices.append(j - 1)
    return indices


identity = lambda x: x


def squared_error(x, y, sigma=1):
    """
    Radial-basis (Gaussian) similarity between x and y.

    For (N, D) arrays x and y the similarity is

        d(x, y) = exp( -sum_k (x_k - y_k)^2 / (2 * sigma^2) )

    summed over all D columns. Supports numpy masked arrays so
    missing observations can be skipped rather than counted as
    large errors.

    Args:
        x: (N, D) array of values.
        y: (N, D) array of values.
        sigma: kernel bandwidth.

    Returns:
        distance: scalar total similarity as above.
    """
    dx = (x - y) ** 2
    d = np.ma.sum(dx, axis=1)
    return np.exp(-d / (2.0 * sigma ** 2))


def gaussian_noise(x, sigmas):
    """
    Add diagonal-covariance normally-distributed noise to x.

    Args:
        x: (N, D) array of values.
        sigmas: D-element vector of standard deviations per column.

    Returns:
        x plus element-wise Gaussian noise.
    """
    n = np.random.normal(np.zeros(len(sigmas)),
                         sigmas,
                         size=(x.shape[0], len(sigmas)))
    return x + n


def t_noise(x, sigmas, df=1.0):
    """
    Add diagonal-covariance Student-t-distributed noise to x.

    Heavier tails than Gaussian; useful when outliers in the
    dynamics are expected.

    Args:
        x: (N, D) array of values.
        sigmas: D-element vector of scales per column.
        df: degrees of freedom (shape of the t distribution).
            Must be a scalar.
    """
    n = (np.random.standard_t(df, size=(x.shape[0], len(sigmas)))
         * sigmas)
    return x + n


def cauchy_noise(x, sigmas):
    """
    Add diagonal-covariance Cauchy-distributed noise to x.

    Even heavier tails than Student-t; the Cauchy has no defined
    variance so "sigmas" here is just a per-column scale.

    Args:
        x: (N, D) array of values.
        sigmas: D-element vector of scales per column.
    """
    n = (np.random.standard_cauchy(size=(x.shape[0], len(sigmas)))
         * np.array(sigmas))
    return x + n


def independent_sample(fn_list):
    """
    Build a sampler from a list of per-column samplers.

    Each entry of fn_list is a function sample(n) -> ndarray of
    length n. The returned function takes n and stacks the outputs
    as columns of an (n, D) array so the SMC filter's prior_fn
    hook can be built compositionally for independent columns.

    Args:
        fn_list: list of functions of the form sample(n) that
            each draw n samples from a scalar distribution.

    Returns:
        sample_fn: a function of n that draws from every sampler
            in fn_list and concatenates the results as columns.
    """

    def sample_fn(n):
        """
        Draw n samples from each function in fn_list and stack
        them as columns of one array.
        """
        return np.stack([fn(n) for fn in fn_list]).T

    return sample_fn


class ParticleFilter(object):
    """SMC particle filter over an (N, D) particle array.

    Each update runs predict / weight / optional-resample. After
    update(), the filter exposes the usual posterior summaries
    (mean_state, cov_state, map_state, n_eff, weight_entropy,
    weight_informational_energy) plus the raw `particles` and
    `weights` arrays. `original_particles` is the (N, D) snapshot
    *before* random-prior replenishment, useful when computing
    expectations against the pre-jitter sample set.
    """

    def __init__(self, prior_fn,
                 observe_fn=None,
                 resample_fn=None,
                 n_particles=200,
                 dynamics_fn=None,
                 noise_fn=None,
                 weight_fn=None,
                 resample_proportion=None,
                 column_names=None,
                 internal_weight_fn=None,
                 transform_fn=None,
                 n_eff_threshold=1.0):
        """
        Construct a ParticleFilter.

        Args:
            prior_fn: function(n) -> states. Generates N samples
                from the prior over internal states as an (N, D)
                particle array.
            observe_fn: function(states) -> observations.
                Transformation from the internal state to the
                sensor state. Takes an (N, D) array of states and
                returns the expected sensor output (e.g. a
                (N, W, H) tensor if generating W x H images).
            resample_fn: A resampling function weights (N,) ->
                indices (N,). Defaults to resample (systematic).
            n_particles: int - number of particles in the filter.
            dynamics_fn: function(states) -> states. Dynamics
                function, which takes an (N, D) state array and
                returns a new one with the dynamics applied.
            noise_fn: function(states) -> states. Noise function;
                takes a state vector and returns a new one with
                noise added.
            weight_fn: function(hypothesized, real) -> weights.
                Computes similarity between the real sensed
                variable and the per-particle hypothesis returned
                by observe_fn. Must return a strictly positive
                similarity (higher = more similar); e.g. an RBF
                kernel like squared_error.
            internal_weight_fn: function(states, observed) ->
                weights. Reweights the particles based on their
                *internal* state. Used to force particles inside
                bounds, etc. Returns a strictly positive N-vector.
            transform_fn: function(states, weights) ->
                transformed_states. Applied at the very end of the
                update step if specified. Updates the attribute
                transformed_particles. Useful when the particle
                state needs to be projected into a different space
                for downstream consumers.
            resample_proportion: float - proportion of samples to
                draw from the prior on each iteration.
            column_names: list[str] - names of each column of the
                state vector (purely informational).
            n_eff_threshold: float in [0.0, 1.0] - effective sample
                size at which resampling fires. Values < 1.0 let
                samples propagate without the resampling step until
                n_eff drops below the specified threshold.
        """
        self.resample_fn = resample_fn or resample
        self.column_names = column_names
        self.prior_fn = prior_fn
        self.n_particles = n_particles
        self.init_filter()
        self.n_eff_threshold = n_eff_threshold
        self.d = self.particles.shape[1]
        self.observe_fn = observe_fn or identity
        self.dynamics_fn = dynamics_fn or identity
        self.noise_fn = noise_fn or identity
        self.weight_fn = weight_fn or squared_error
        self.weights = np.ones(self.n_particles) / self.n_particles
        self.transform_fn = transform_fn
        self.transformed_particles = None
        self.resample_proportion = resample_proportion or 0.0
        self.internal_weight_fn = internal_weight_fn
        self.original_particles = np.array(self.particles)
        self.original_weights = np.array(self.weights)

    def copy(self):
        """
        Return an exact copy of this filter at its current state.

        The copy can be run forward independently of the original.
        Beware that if any of the injected functions (e.g. dynamics)
        are stateful, behavior might not be independent - prefer
        stateless callables.

        Returns:
            A new, independent ParticleFilter instance.
        """
        new_copy = ParticleFilter(observe_fn=self.observe_fn,
                                  resample_fn=self.resample_fn,
                                  n_particles=self.n_particles,
                                  prior_fn=self.prior_fn,
                                  dynamics_fn=self.dynamics_fn,
                                  weight_fn=self.weight_fn,
                                  resample_proportion=self.resample_proportion,
                                  column_names=self.column_names,
                                  internal_weight_fn=self.internal_weight_fn,
                                  transform_fn=self.transform_fn,
                                  n_eff_threshold=self.n_eff_threshold)

        for array in ("particles",
                      "original_particles",
                      "original_weights",
                      "weights"):
            setattr(new_copy, array, np.array(getattr(self, array)))

        for array in ("mean_hypothesis",
                      "mean_state",
                      "map_state",
                      "map_hypothesis",
                      "hypotheses",
                      "n_eff",
                      "weight_informational_energy",
                      "weight_entropy"):
            if hasattr(self, array):
                setattr(new_copy,
                        array,
                        getattr(self, array).copy())

        return new_copy

    def predictor(self, n=None, observed=None):
        """
        Return a generator that runs a *copy* of the filter
        forward for prediction.

        Yields the copied filter object at each step. Useful for
        making predictions without inference affecting the live
        filter state.

        By default the prediction filter runs without observations.
        Pass observed to set the initial observation; use
        generator.send() to push subsequent observations. A step
        in which no send() occurs reverts to prediction without
        observation. If n is specified the generator runs for n
        steps, otherwise it runs indefinitely.

        Args:
            n: int or None - number of steps to run for. None runs
                forever.
            observed: initial observed output, in the same format
                observe_fn() produces. Typically the input from
                the sensor observing the process (e.g. a camera
                image). None skips the observation step.
        """
        copy = self.copy()
        observed = None
        if n is not None:
            for _ in range(n):
                copy.update(observed)
                observed = yield copy
        else:
            while True:
                copy.update(observed)
                observed = yield copy

    def init_filter(self, mask=None):
        """
        Initialize the filter by drawing samples from the prior.

        Args:
            mask: optional boolean mask specifying the elements of
                the particle array to draw from the prior. None
                (default) implies all particles will be resampled
                (i.e. a complete reset).
        """
        new_sample = self.prior_fn(self.n_particles)

        if mask is None:
            self.particles = new_sample
        else:
            self.particles[mask, :] = new_sample[mask, :]

    def update(self, observed=None, **kwargs):
        """
        Update the state of the particle filter given an
        observation.

        Runs one iteration of the predict / weight / resample loop
        described in the module docstring. When observed is None
        the observation step is skipped and the filter runs in
        prediction-only mode.

        Args:
            observed: the observed output in the same format as
                observe_fn() produces. Typically a sensor reading.
                Pass None to run a prediction-only step.
            **kwargs: forwarded to every injected function:
                observe_fn(y, **kwargs),
                weight_fn(x, **kwargs),
                dynamics_fn(x, **kwargs),
                noise_fn(x, **kwargs),
                internal_weight_fn(x, y, **kwargs),
                transform_fn(x, **kwargs).
        """

        self.particles = self.noise_fn(
            self.dynamics_fn(self.particles, **kwargs),
            **kwargs)

        self.hypotheses = self.observe_fn(self.particles, **kwargs)

        if observed is not None:
            # Compute similarity to observations; force to be
            # positive.
            if (type(observed) == list
                or type(observed) == tuple
                or type(observed) == float
                or type(observed) == int):
                observed = np.array(observed, dtype=np.float64)

            weights = np.clip(self.weights
                              * np.array(self.weight_fn(
                                         self.hypotheses.reshape(self.n_particles,
                                                       -1),
                                         observed.reshape(1, -1),
                                         **kwargs)),
                              0,
                              np.inf)
        else:
            # No observation, so every particle keeps its current
            # weight unchanged.
            weights = self.weights * np.ones((self.n_particles,))

        # Optional reweighting based on internal state; most
        # filters don't use this, but it is a useful way of
        # combining forward and inverse models.
        if self.internal_weight_fn is not None:
            internal_weights = self.internal_weight_fn(
                self.particles,
                observed,
                **kwargs)
            internal_weights = np.clip(internal_weights, 0, np.inf)
            internal_weights = (internal_weights
                                / np.sum(internal_weights))
            weights *= internal_weights

        self.weight_normalization = np.sum(weights)
        self.weights = weights / self.weight_normalization

        # Effective sample size and entropy of the weighting
        # vector. Useful statistics for adaptive particle
        # filtering; n_eff triggers resampling below.
        self.n_eff = ((1.0 / np.sum(self.weights ** 2))
                      / self.n_particles)
        self.weight_informational_energy = np.sum(
            self.weights ** 2)
        self.weight_entropy = np.sum(
            self.weights * np.log(self.weights))

        # Preserve current sample set before any replenishment.
        self.original_particles = np.array(self.particles)

        self.mean_hypothesis = np.sum(
            self.hypotheses.T * self.weights,
            axis=-1).T
        self.mean_state = np.sum(
            self.particles.T * self.weights,
            axis=-1).T
        self.cov_state = np.cov(self.particles,
                                rowvar=False,
                                aweights=self.weights)

        argmax_weight = np.argmax(self.weights)
        self.map_state = self.particles[argmax_weight]
        self.map_hypothesis = self.hypotheses[argmax_weight]
        self.original_weights = np.array(self.weights)

        if self.transform_fn:
            self.transformed_particles = self.transform_fn(
                self.original_particles,
                self.weights,
                **kwargs)
        else:
            self.transformed_particles = self.original_particles

        # Resampling step (systematic by default).
        if self.n_eff < self.n_eff_threshold:
            indices = self.resample_fn(self.weights)
            self.particles = self.particles[indices, :]
            self.weights = (np.ones(self.n_particles)
                            / self.n_particles)

        # Optionally replace a fraction of particles with fresh
        # draws from the prior (kidnapped-robot replenishment).
        if self.resample_proportion > 0:
            random_mask = (np.random.random(
                           size=(self.n_particles,))
                           < self.resample_proportion)
            self.resampled_particles = random_mask
            self.init_filter(mask=random_mask)
