import sys

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import zscore
from tqdm import tqdm


def response_reliability(single_trial_responses, return_all_correlations=False):
    """
    compute response reliability as the correlation between a left out trial
    and the average response for all other trials for a given stimulus.

    ARGS:
        single_trial_responses: a 2d array of shape trial x channels with trials for one stimulus

    RETURNS:
        reliability of the stimulus response
        optional: the correlations for each trial with the mean over the remaining trials
    """
    # for each response, compare it to the mean response across all other trials
    reliabilities = []
    indices = np.arange(len(single_trial_responses))
    for i in indices:
        one = single_trial_responses[i]
        others = indices != i
        avg_others = np.mean(single_trial_responses[others], axis=0)
        reliabilities.append(np.corrcoef(one, avg_others)[0, 1])
    if not return_all_correlations:
        return np.mean(reliabilities)
    else:
        return np.mean(reliabilities), reliabilities


def response_reliability_for_stimuli(X, y, stimuli):
    """
    compute response reliabilities for a set of stimuli

    ARGS:
        X: a 2d matrix of shape trials x channels
        y: a vector with stimulus ids
        stimuli: a list of unique stimuli to compute reliabilities for

    RETURNS:
        a vector of reliability scores for each stimulus
    """
    assert len(stimuli) == len(np.unique(stimuli)), (
        "stimuli should not contain duplicates"
    )

    reliabilities = np.empty(len(stimuli))
    for i, stim in enumerate(stimuli):
        idx = y == stim
        reliabilities[i] = response_reliability(X[idx])
    return reliabilities


def response_reliability_for_stimulus_and_time(X, y, stimuli):
    """
    compute response reliabilities over time for a set of stimuli

    ARGS:
        X: a numpy ndarray of shape trials x channels x time
        y: a vector of stimulus ids for each trial
        stimuli: list of stimuli for which to compute stimulus responses

    RETURNS:
        a matrix of reliabilities over time for each stimulus
    """
    reliabilities = np.empty((len(stimuli), X.shape[-1]))
    tindices = np.arange(X.shape[-1])
    for tidx in tindices:
        Xbin = X[..., tidx]
        reliabilities[:, tidx] = response_reliability_for_stimuli(Xbin, y, stimuli)
    return reliabilities


def response_reliability_for_electrode_sampled(
    X, y, nsamples=10_000, progress=False, parallel=False
):
    """
    Compute the response reliability (oracle correlation) for a set of electrodes

    ARGS:
        X   -   trials x channels ( x time)  first two axes are mandatory, additional axes are supported
        y   -   class to average over
    """
    unique_stimuli, counts = np.unique(y, return_counts=True)
    nstim = len(unique_stimuli)
    navg = np.min(counts) - 1  # leave at least one stim to compare

    assert navg > 0, "need at least two repeats for all stimuli."

    reliabs = np.empty((nsamples, *X.shape[1:]))
    reliabs.fill(np.nan)
    sample_iter = np.arange(nsamples)
    # optional progress bar
    if progress and not parallel:
        sample_iter = tqdm(sample_iter, file=sys.stdout)

    # set up computation for each sample
    def _compute_sample():
        # init response arrays
        avg_responses = np.empty(
            (nstim, *X.shape[1:])
        )  # one response per stim, averaged
        test_responses = np.empty(
            (nstim, *X.shape[1:])
        )  #  one response per stim, held out

        avg_responses.fill(np.nan)
        test_responses.fill(np.nan)

        # iterate overt stimuli and build responses
        for j, stim in enumerate(unique_stimuli):
            Xstim = X[y == stim]
            idx = np.arange(len(Xstim))
            np.random.shuffle(idx)

            avg_idx = idx[:navg]
            test_idx = idx[navg]

            avg_responses[j] = Xstim[avg_idx].mean(axis=0)
            test_responses[j] = Xstim[test_idx]

        # compute oracle correlations over axis 1 (electrodes)
        # if X has more than two axes the operation is broadcast over
        # the remaining axes
        # for each electrode, we correlate the vector of responses to all stimuli:
        #
        # correlation is the normalized dot product of z-scored responses
        # note the below is not memory efficient since it
        # causes writing of intermediate results to memory

        # -- z-score observations:
        avg_responses = zscore(avg_responses, axis=0)
        test_responses = zscore(test_responses, axis=0)

        # -- dot product over first dim, mean corrected for degrees of freedom
        return (1 / (nstim - 1)) * np.sum(avg_responses * test_responses, axis=0)

    # compute, potentially in parallel
    if parallel:
        res_generator = Parallel(n_jobs=-1, verbose=0, return_as="generator")(
            delayed(_compute_sample)() for _ in range(nsamples)
        )

        if progress:
            res_generator = tqdm(res_generator, file=sys.stdout, total=nsamples)

        for i, res in enumerate(res_generator):
            reliabs[i] = res

    else:
        for i in sample_iter:
            reliabs[i] = _compute_sample()

    return np.mean(reliabs, axis=0), np.std(
        reliabs, axis=0
    )  # mean and std of sample estimates
