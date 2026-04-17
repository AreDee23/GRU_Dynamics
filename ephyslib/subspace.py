import sys

import numpy as np
from scipy.linalg import svd
from sklearn.metrics import explained_variance_score, r2_score
from tqdm import tqdm


def compute_projection_matrix_onto_n_columns(W, dims, checks=True, progress=True):
    """
    compute a projection matrix onto the first dims basis vectors of orthonormal basis vectors in W
    Each column in W is a basis vector
    """
    if checks:
        assert len(W.shape) == 2, f"expexted two axes, got shape: {W.shape}"
        assert W.shape[0] == W.shape[1], f"expected a square matrix, got: {W.shape}"
        assert np.allclose(W @ W.T, np.eye(W.shape[0])), "W is not orthogonal"
        assert np.allclose(np.linalg.norm(W, axis=0), np.ones(W.shape[1])), (
            "basis vectors are not normalized to have unit norm"
        )

    P = W[:, :dims] @ W[:, :dims].T
    return P


def compute_reduced_rank_regression_curves(
    Xpred_train, Xtrue_train, Xpred_test, Xtrue_test, progress=True
):
    # perform SVD on the predictions (train set)
    U, s, Vh = svd(Xpred_train)

    # Note:
    # U has the left singular vectors as columns
    # Vh has the right singular vectors as ROWS
    # s has the singular values
    # U and Vh are orthonormal matrices (orthogonal and norm 1 for each row/column)
    # Vh has the dimensionality of the target space, each row defines a basis vector

    # compute the projection matrix onto n components of the target space
    dims = np.arange(1, Vh.shape[0] + 1)
    if progress:
        dim_iter = tqdm(dims, file=sys.stdout)
    else:
        dim_iter = dims

    r2s_train = []
    r2s_test = []
    for n in dim_iter:
        P = compute_projection_matrix_onto_n_columns(
            Vh.T, n
        )  # Vh has bases as rows, projection matrix is in column format
        Xpred_train_sub = Xpred_train @ P
        Xpred_test_sub = Xpred_test @ P

        train_score = r2_score(Xtrue_train, Xpred_train_sub)
        test_score = r2_score(Xtrue_test, Xpred_test_sub)

        r2s_train.append(train_score)
        r2s_test.append(test_score)

    decomp = {"U": U, "s": s, "Vh": Vh}
    return r2s_train, r2s_test, dims, decomp


def find_subspace(X_predicted, X_true, threshold=0.99, progress=True, mode="fraction"):
    """
    Performs SVD on the prediction from a model and performs SVD
    to determine the number of independent components needed for good performance.


    X_predicted    - matrix containing the predicted multivariate target signal [n_samples, n_targets]
    X_true         - the true target signal [n_samples, n_targets]
    threshold      - float in (0, 1] to determine the fraction of predictive performance to retain. Performance is measured in R^2

    mode           - fraction or max, for fraction use threshold to determine
                     fraction of variance to keep. For max, choose best performance
                     the latter corresponds to reduced rank regression, however
                     sometimes no peak exists. For this case, threshold is useful
                     if many components are almost 0
    """
    assert mode in ["fraction", "max"], "invalid mode."
    # perform SVD on the predictions
    U, s, Vh = svd(X_predicted)

    # Note:
    # U has the left singular vectors as columns
    # Vh has the right singular vectors as ROWS
    # s has the singular values
    # U and Vh are orthonormal matrices (orthogonal and norm 1 for each row/column)
    # Vh has the dimensionality of the target space, each row defines a basis vector

    # compute the projection matrix onto n components of the target space
    dim_iter = np.arange(1, Vh.shape[0] + 1)
    if progress:
        dim_iter = tqdm(dim_iter, file=sys.stdout)

    r2s = []
    for n in dim_iter:
        P = compute_projection_matrix_onto_n_columns(
            Vh.T, n
        )  # Vh has bases as rows, projection matrix is in column format
        X_predicted_sub = X_predicted @ P
        r2s.append(r2_score(X_true, X_predicted_sub))

    r2s = np.array(r2s)
    r2s_frac = r2s / r2_score(X_true, X_predicted)

    # find elements needed for cutoff
    if mode == "fraction":
        idx = np.where(r2s_frac > threshold)[0][0]
    else:
        idx = np.argmax(r2s_frac)
    n_dims_subspace = idx + 1  # indices are 0 indexed

    perfs = {
        "r2": r2s,
        "r2_frac": r2s_frac,
    }

    decomp = {"U": U, "s": s, "Vh": Vh}

    P = compute_projection_matrix_onto_n_columns(Vh.T, n_dims_subspace)

    return P, n_dims_subspace, perfs, decomp


def pc_pc_magnitude_ratio(X_source, W, return_eigv=False):
    U, s, eigv_source = svd(X_source)
    expvar_source = (s**2) / (X_source.shape[1] - 1)
    eigv_target = eigv_source @ W.T
    norm_target = np.linalg.norm(eigv_target, axis=1)

    frac_source = expvar_source / np.sum(expvar_source)
    frac_target = (norm_target * expvar_source) / np.sum(norm_target * expvar_source)

    if not return_eigv:
        return frac_source, frac_target
    else:
        return frac_source, frac_target, eigv_source, eigv_target


# def pc_pc_magnitude_ratio_crossvalidated(X, y, W, return_eigv=False):
#     nchan = X.shape[1]
#     nstim = len(np.unique(y))
#     uy = np.sort(np.unique(y))

#     x1 = np.empty((nstim, nchan))
#     x2 = np.empty((nstim, nchan))

#     pca = PCA()

#     eigvals_cv = []
#     eigvals_nocv = []

#     # iterate over samples
#     for i in tqdm(range(nsamples)):
#         # get samples per stimulus
#         for j, stim in enumerate(uy):
#             idx_stim = np.where(y == stim)[0]
#             np.random.shuffle(idx_stim)  # shuffle in place
#             # get two samples for the stimulus - without replacement
#             # and add to train and test
#             x1[j] = X[idx_stim[0]]
#             x2[j] = X[idx_stim[1]]

#         # compute SVD on one set of stimuli
#         # -- eigv is the basis defined by the eigenvectors

#         U, s, eigv = svd(x1)
#         # x1_u =
#         raise NotImplementedError("not implemented.")


def projection_onto_nth_pc(eigvecs, n):
    """
    Compute a matrix that projects the input data [n samples, n dims] onto the nth principle component.

    n is zero-indexed and must be in [0, eigvecs.shape[0] - 1]

    By convention, the matrix eigvecs has eigenvectors as rows!
    This is compatible with the output of svd, where the matrix
    of eigenvectors is Vh:

    U, s, Vh = svd(X)

    """
    assert np.allclose(np.linalg.norm(eigvecs, axis=1), np.ones(eigvecs.shape[0])), (
        "Eigenvectors must have norm 1 by convention"
    )

    # each row is a basis, select the nth basis
    basis = eigvecs[n][np.newaxis, :]
    P = basis.T
    return P


def frac_explained_variance_for_target_pcs(Y, Ypred):
    """
    For two matrices Y and Ypred, where Y is a true signal and
    Ypred is a prediction of Y (usually the output of a regression),
    compute how the variance explained by the model distributes over PCs in the target signal.

    Returns two arrays:

        expvars_prediction  - the fraction of variance for each PC in Y
                              that is explained by the corresponding direction in Ypred

        frac_expvars        - the fraction of variance in Y captured by the PCs, (equivalent to the explained variance obtained by PCA on Y)

    If Y is z-scored, then the sum of the fractions of variance explained for each PC add up to the total variance explained by the model:

    sum(expvars_prediction * frac_expvars) = explained_variance_score(Y, Ypred)

    If Y is not z-scored, the relationship holds for explained_variance_score(Y, Ypred, multioutput='variance_weighted')

    """
    assert np.allclose(np.mean(Y, axis=0), np.zeros(Y.shape[1])), "Y must be centered"
    expvars_prediction = []
    _, s, Vh = svd(Y)
    expvars = (s**2) / (Y.shape[1] - 1)
    frac_expvars = expvars / np.sum(expvars)  # fraction of variance in each PC

    for i in range(Y.shape[1]):
        P_pc = projection_onto_nth_pc(Vh, i)
        Y_pc = Y @ P_pc
        Ypred_pc = Ypred @ P_pc
        expvars_prediction.append(explained_variance_score(Y_pc, Ypred_pc))

    return np.array(expvars_prediction), frac_expvars
