import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import pdist, squareform
from scipy.stats import Covariance
from sklearn.linear_model import LinearRegression
from tqdm import tqdm


def compute_robust_rdm(
    X,
    y,
    stimuli,
    navg,
    nsamples,
    metric,
    whiten=False,
    fudge=1e-8,
    cov=None,
    progress=False,
    parallel=False,
    max_workers=-1,
    pool=None,
):
    if (not progress) or parallel:
        iter = range(nsamples)
    else:
        iter = tqdm(range(nsamples), file=sys.stdout)

    def _compute_sample(cov=cov):
        stim_responses = np.empty((len(stimuli), X.shape[1]))
        residuals = []

        for j, s in enumerate(stimuli):
            stimidx = np.where(y == s)[0]
            idx_sample = np.random.choice(stimidx, size=navg, replace=False)
            stim_responses[j] = X[idx_sample].mean(axis=0)

            if whiten and cov is None:
                stim_res = X[idx_sample] - stim_responses[j][None, :]
                residuals.append(stim_res)

        if whiten:
            if cov is None:
                residuals = np.concatenate(residuals)
                covmat = np.cov(residuals, rowvar=False)
            else:
                covmat = cov.copy()  # ensure a local copy of cov

            covmat = (
                covmat + np.eye(len(covmat)) * fudge
            )  # regularize (shrink towards diagonal). This ensures the matrix can be inverted and helps with measurement error
            P = np.linalg.inv(covmat)
            cov_obj = Covariance.from_precision(P)
            stim_responses = cov_obj.whiten(stim_responses)

        return pdist(stim_responses, metric=metric)

    if parallel:
        if pool is None:
            pool = Parallel(n_jobs=max_workers, verbose=0, return_as="generator")
        res_generator = pool(delayed(_compute_sample)() for _ in range(nsamples))

        if progress:
            res_generator = tqdm(res_generator, file=sys.stdout, total=nsamples)

        rdm_samples = np.array([res for res in res_generator])

    else:
        rdm_samples = np.array([_compute_sample() for _ in iter])

    rdm = rdm_samples.mean(axis=0)
    return rdm


def create_model(df, column):
    vals = df[column].values
    model = vals[:, None] @ vals[None, :]
    model = (-model) + 1
    # make sure diagonal is zero
    model -= np.diag(np.diag(model))
    return squareform(model)


def unique_variance_per_model(
    models, rdm, zscore=False, fit_intercept=False, positive=True
):
    assert len(rdm.shape) == 1, f"expected a flat upper triangular rdm, got {rdm.shape}"
    assert models.shape[1] == len(rdm), (
        "number of entries in model rdms must match that of the target rdm"
    )

    y = rdm[:, None]  # each entry is a target
    x = models.T

    if zscore:
        y = (y - y.mean()) / y.std()
        x = (x - x.mean(axis=0, keepdims=True)) / x.std(axis=0, keepdims=True)

    regression = LinearRegression(fit_intercept=fit_intercept, positive=positive)
    regression.fit(x, y)
    full_model_var = regression.score(x, y)

    partial_model_vars = []
    for i in range(x.shape[1]):
        xsub = np.delete(x, i, axis=1)
        regression.fit(xsub, y)
        partial_model_vars.append(regression.score(xsub, y))

    partial_model_vars = np.array(partial_model_vars)
    unique_vars = full_model_var - partial_model_vars
    return full_model_var, partial_model_vars, unique_vars


def unique_variance_per_model_with_permtest(
    models,
    rdm,
    permutations,
    zscore=False,
    fit_intercept=False,
    positive=True,
    with_tqdm=False,
):
    assert len(rdm.shape) == 1, f"expected a flat upper triangular rdm, got {rdm.shape}"
    assert models.shape[1] == len(rdm), (
        "number of entries in model rdms must match that of the target rdm"
    )

    y = rdm[:, None]  # each entry is a target
    x = (
        models.copy().T
    )  # ensure we do not modify original models array for later perm test

    if zscore:
        y = (y - y.mean()) / y.std()
        x = (x - x.mean(axis=0, keepdims=True)) / x.std(axis=0, keepdims=True)

    regression = LinearRegression(fit_intercept=fit_intercept, positive=positive)
    regression.fit(x, y)
    full_model_var = regression.score(x, y)

    partial_model_vars = []
    for i in range(x.shape[1]):
        xsub = np.delete(x, i, axis=1)
        regression.fit(xsub, y)
        partial_model_vars.append(regression.score(xsub, y))

    # compute distributions over full models with each single predictor shuffled
    def compute_shuffled_distribution_for_model(model_idx):
        shuff_perfs = []

        if not with_tqdm:
            iterator = permutations
        else:
            iterator = tqdm(permutations, file=sys.stdout)

        for perm in iterator:
            models_shuff = (
                models.copy()
            )  # create a fresh copy of models prior to any z-scoring
            x_shuff = models_shuff.T

            # shuffle the selected predictor
            # --- to do so, convert to full [n x n] square form
            # --- jointly shuffle rows and columns
            # --- then convert back to flat upper triangular form
            shuff_model = squareform(
                squareform(x_shuff[:, model_idx])[perm, :][:, perm]
            )
            x_shuff[:, model_idx] = shuff_model

            # apply same z-scoring as for the 'true' models
            if zscore:
                x_shuff = (x_shuff - x_shuff.mean(axis=0, keepdims=True)) / x_shuff.std(
                    axis=0, keepdims=True
                )

            # get explained variance for the set of models with the selected model shuffled
            regression = LinearRegression(
                fit_intercept=fit_intercept, positive=positive
            )
            regression.fit(x_shuff, y)
            full_model_var_shuff = regression.score(x_shuff, y)
            shuff_perfs.append(full_model_var_shuff)

        return np.array(shuff_perfs)

    shuff_distributions_per_model = []
    for i in range(x.shape[1]):
        print(f"computing {len(permutations)} shuffled full models for predictor {i}")
        shuff_dist = compute_shuffled_distribution_for_model(i)
        shuff_distributions_per_model.append(shuff_dist)

    # shape: [n_model x n_perm]
    shuff_distributions_per_model = np.array(shuff_distributions_per_model)

    # shape: [n_model]
    partial_model_vars = np.array(partial_model_vars)

    # shape: [n_model]
    unique_vars = full_model_var - partial_model_vars

    unique_dist_per_shuff_model = (
        shuff_distributions_per_model - partial_model_vars[:, None]
    )  # broadcast over permutations

    return (
        full_model_var,
        partial_model_vars,
        unique_vars,
        shuff_distributions_per_model,  # full model variance with permutations for each model
        unique_dist_per_shuff_model,  # additional variance explained by adding shuffled model
    )
