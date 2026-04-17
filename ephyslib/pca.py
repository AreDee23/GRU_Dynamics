import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

def cvPCA(X,y, nsamples=1000):
    """
    crossvalidated PCA algorithm proposed in
    Stringer, Carsen, et al. "High-dimensional geometry of population responses in visual cortex." Nature 571.7765 (2019): 361-365.

    This variant of PCA isolates stimulus related variance from other variance ("noise") by crossvalidating using the stimuli.
    The procedure is as follows:

    For a repeated experiment where each condition is tested multiple times, repeatedly sample two trials per condition and
    save them as two datasets X1 and X2.

    PCA is performed on X1, and crossvalidated variance in the direction of each PC u is computed as

    X1 @ u X2.T / (n - 1)

    For many repeats this converges on the 'reliable' variance in the direction of the PCs
    (under a set of assumptions described in the paper, such as independent noise with mean 0).

    ARGS:
        X           - a data matrix of shape [n_trials, n_channels]
        y           - stimulus labels [n_trials,]. Must have at least 2 repeats per stimulus
        nsamples    - number of random splits to use for crossvalidation

    RETURNS:
        eigvals_cv      - crossvalidated variance in the direction of each PC [nsamples, min(n_trials, n_channels)]
        eigvals_nocv    - non crossvalidated variance in the direction of each PC [nsamples, min(n_trials, n_channels)]
                          computed in the same way as crossvalidated variance, but computing variance for x1 with itself
                          in each fold.
    """
    nchan = X.shape[1]
    nstim = len(np.unique(y))
    uy = np.sort(np.unique(y))

    x1 = np.empty((nstim, nchan))
    x2 = np.empty((nstim, nchan))

    pca = PCA()

    eigvals_cv = []
    eigvals_nocv = []

    # iterate over samples
    for i in tqdm(range(nsamples)):
        # get samples per stimulus
        for j, stim in enumerate(uy):
            idx_stim = np.where(y == stim)[0]
            np.random.shuffle(idx_stim)  # shuffle in place
            # get two samples for the stimulus - without replacement
            # and add to train and test
            x1[j] = X[idx_stim[0]]
            x2[j] = X[idx_stim[1]]

        pca.fit(x1)

        # project onto pcs
        x1_pc = pca.transform(x1)
        x2_pc = pca.transform(x2)

        # get crossvalidated variance on each pc
        eigv_split = ( x1_pc.T @ x2_pc ) / (len(x1_pc) - 1)  # unbiased estimator, correct for dof
        eigvals_cv.append(np.diag(eigv_split))

        # get eigenvalues for train data (no crossvalidation)
        eigvals_nocv.append(pca.explained_variance_)

    # collect samples and return
    return np.array(eigvals_cv), np.array(eigvals_nocv)
