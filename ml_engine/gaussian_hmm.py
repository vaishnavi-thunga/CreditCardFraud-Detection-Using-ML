import numpy as np

from scipy.special import logsumexp
from sklearn.cluster import KMeans


class GaussianHMM:

    def __init__(
        self,
        n_components=3,
        covariance_type="diag",
        n_iter=100,
        random_state=42,
        tol=0.01
    ):

        if covariance_type != "diag":
            raise ValueError(
                "Only diagonal covariance is supported."
            )

        self.n_components = n_components
        self.n_iter = n_iter
        self.random_state = random_state
        self.tol = tol

        self.min_covar = 1e-4
        self.eps = 1e-12

        self.history_ = []
        self.converged_ = False

    # Initialize model parameters

    def _initialize(self, X):

        k = self.n_components

        kmeans = KMeans(
            n_clusters=k,
            random_state=self.random_state,
            n_init=10
        )

        labels = kmeans.fit_predict(X)

        self.means_ = kmeans.cluster_centers_

        self.covars_ = np.zeros_like(
            self.means_
        )

        for i in range(k):

            cluster = X[labels == i]

            if len(cluster) > 1:

                self.covars_[i] = np.var(
                    cluster,
                    axis=0
                )

            else:

                self.covars_[i] = np.var(
                    X,
                    axis=0
                )

        self.covars_ = np.maximum(
            self.covars_,
            self.min_covar
        )

        self.startprob_ = np.full(
            k,
            1.0 / k
        )

        self.transmat_ = np.full(
            (k, k),
            0.2 / (k - 1)
        )

        np.fill_diagonal(
            self.transmat_,
            0.8
        )

    # Gaussian emission probabilities

    def _log_emissions(self, X):

        X = np.asarray(X, dtype=float)

        differences = (
            X[:, None, :] -
            self.means_[None, :, :]
        )

        values = (
            np.log(
                2 * np.pi * self.covars_
            )[None, :, :]
            +
            differences ** 2 /
            self.covars_[None, :, :]
        )

        return -0.5 * np.sum(
            values,
            axis=2
        )

    # Forward algorithm

    def _forward(self, emissions):

        T = len(emissions)
        k = self.n_components

        alpha = np.zeros((T, k))

        log_start = np.log(
            self.startprob_
        )

        log_transition = np.log(
            self.transmat_
        )

        alpha[0] = (
            log_start + emissions[0]
        )

        for t in range(1, T):

            alpha[t] = (
                emissions[t]
                +
                logsumexp(
                    alpha[t - 1][:, None]
                    + log_transition,
                    axis=0
                )
            )

        likelihood = logsumexp(
            alpha[-1]
        )

        return alpha, likelihood

    # Backward algorithm

    def _backward(self, emissions):

        T = len(emissions)
        k = self.n_components

        beta = np.zeros((T, k))

        log_transition = np.log(
            self.transmat_
        )

        for t in range(T - 2, -1, -1):

            beta[t] = logsumexp(

                log_transition
                + emissions[t + 1][None, :]
                + beta[t + 1][None, :],

                axis=1

            )

        return beta

    # Baum-Welch training algorithm

    def fit(self, X, lengths=None):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or len(X) == 0:
            raise ValueError(
                "X must be a non-empty 2D array."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "X contains invalid values."
            )

        if self.n_components < 2:
            raise ValueError(
                "At least two hidden states are required."
            )

        if lengths is None:
            lengths = [len(X)]

        if (
            sum(lengths) != len(X)
            or any(length <= 0 for length in lengths)
        ):
            raise ValueError(
                "Invalid sequence lengths."
            )

        self._initialize(X)

        self.history_ = []
        self.converged_ = False

        boundaries = np.cumsum(lengths)[:-1]

        sequences = np.split(
            X,
            boundaries
        )

        k = self.n_components

        features = X.shape[1]

        previous_likelihood = -np.inf

        for iteration in range(self.n_iter):

            start_counts = np.zeros(k)

            transition_counts = np.zeros(
                (k, k)
            )

            state_weights = np.zeros(k)

            weighted_sum = np.zeros(
                (k, features)
            )

            weighted_square_sum = np.zeros(
                (k, features)
            )

            total_likelihood = 0.0

            log_transition = np.log(
                self.transmat_
            )

            for sequence in sequences:

                emissions = self._log_emissions(
                    sequence
                )

                alpha, likelihood = (
                    self._forward(emissions)
                )

                beta = self._backward(
                    emissions
                )

                total_likelihood += likelihood

                # Posterior state probabilities

                log_gamma = alpha + beta

                log_gamma -= logsumexp(
                    log_gamma,
                    axis=1,
                    keepdims=True
                )

                gamma = np.exp(log_gamma)

                start_counts += gamma[0]

                state_weights += gamma.sum(
                    axis=0
                )

                weighted_sum += (
                    gamma.T @ sequence
                )

                weighted_square_sum += (
                    gamma.T @ (sequence ** 2)
                )

                # Posterior transition probabilities

                if len(sequence) > 1:

                    log_xi = (

                        alpha[:-1, :, None]

                        + log_transition[None, :, :]

                        + emissions[1:, None, :]

                        + beta[1:, None, :]

                    )

                    log_xi -= logsumexp(
                        log_xi,
                        axis=(1, 2),
                        keepdims=True
                    )

                    transition_counts += np.exp(
                        log_xi
                    ).sum(axis=0)

            self.history_.append(
                float(total_likelihood)
            )

            print(
                f"Iteration {iteration + 1}: "
                f"Log-Likelihood = "
                f"{total_likelihood:.4f}"
            )

            # Check convergence

            if iteration > 0:

                difference = (
                    total_likelihood
                    - previous_likelihood
                )

                if abs(difference) < self.tol:

                    self.converged_ = True

                    print(
                        "HMM training converged."
                    )

                    break

            # Update initial probabilities

            start_counts += self.eps

            self.startprob_ = (
                start_counts /
                start_counts.sum()
            )

            # Update transition probabilities

            transition_counts += self.eps

            self.transmat_ = (

                transition_counts /

                transition_counts.sum(
                    axis=1,
                    keepdims=True
                )

            )

            # Update Gaussian parameters

            valid = state_weights > self.eps

            self.means_[valid] = (

                weighted_sum[valid] /

                state_weights[valid, None]

            )

            self.covars_[valid] = (

                weighted_square_sum[valid] /

                state_weights[valid, None]

                - self.means_[valid] ** 2

            )

            self.covars_ = np.maximum(
                self.covars_,
                self.min_covar
            )

            previous_likelihood = (
                total_likelihood
            )

        return self

    # Calculate sequence log-likelihood

    def score(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or len(X) == 0:
            raise ValueError(
                "A non-empty sequence is required."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Invalid observation values."
            )

        emissions = self._log_emissions(X)

        _, likelihood = self._forward(
            emissions
        )

        return float(likelihood)