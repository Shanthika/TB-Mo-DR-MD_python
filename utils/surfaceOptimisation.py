import numpy as np
from scipy.spatial.distance import pdist, squareform
from utils.lsqnonlin import lsqnonlin


def etm(depth,depthMax,linkAngle,linkTo,d):
    lambda_ = 10.0

    # Octave's lsqnonlin passes depth as a column while the other inputs
    # remain rows, so these expressions expand to n-by-n blocks.
    depth = np.asarray(depth).reshape(-1)
    depthMax = np.asarray(depthMax).reshape(-1)
    linkAngle = np.asarray(linkAngle).reshape(-1)
    linkTo = np.asarray(linkTo, dtype=int).reshape(-1)
    d = np.asarray(d).reshape(-1)

    depth_col = depth[:, None]
    linked_depth_col = depth[linkTo, None]
    depthError = depthMax[None, :] - depth_col

    linkError = lambda_ * (
        np.sqrt(
            (np.cos(linkAngle)[None, :] * linked_depth_col - depth_col) ** 2
            + (np.sin(linkAngle)[None, :] * linked_depth_col) ** 2
        ) - d[None, :]
    )

    # Transposition only permutes residual entries (and therefore leaves the
    # least-squares problem unchanged); this ordering reproduces Octave's SVD
    # iteration path with NumPy's LAPACK interface.
    return np.concatenate((depthError, linkError), axis=1).T.ravel(order="F")



def surfaceOptimisation(pointsTemplate,pointsImage,camera,depthMax,linkAngle,linkTo,noiseLevelMax):

    nPoints = pointsTemplate.shape[0]
    inp_3D = np.concatenate((pointsTemplate, np.zeros((nPoints, 1))), axis=1)
    D = squareform(pdist(inp_3D)) + noiseLevelMax
    

    camera = camera[0][0][3] 
    iM = np.linalg.inv(camera[:,:3])
    C = -iM@camera[:,-1]
    v = iM@np.concatenate((pointsImage.T, np.ones((1, nPoints))),axis=0)
    v = v / np.linalg.norm(v, axis=0, keepdims=True) 

    d = D[np.arange(nPoints), linkTo]

    # initialization computation
    ind = (linkTo[linkTo[:nPoints]] - np.arange(nPoints)) != 0
    indNP = np.flatnonzero(ind)       # non-pairwise indices
    indP  = np.flatnonzero(~ind)      # pairwise indices


    ind = depthMax[linkTo[indNP]] > d[indNP] / np.tan(linkAngle[indNP])
    indNP_NEL = np.flatnonzero(ind) #the non-pairwise indices with no exact length
    indNP_EL = np.flatnonzero(ind) #the non-pairwise indices with exact length

    # MATLAB uses copy-on-write here; preserve depthMax as the upper bound.
    depthInit = np.array(depthMax, dtype=float, copy=True)
    depthInit[indP] = d[indP] / (2 * np.sin(linkAngle[indP]/2))

    indNP_NEL_A = np.setdiff1d(indNP_NEL,linkTo[indNP_NEL]) # the indices that do not influence other points

    depthInit[indNP_NEL_A] = np.cos(linkAngle[indNP_NEL_A]) * depthMax[linkTo[indNP_NEL_A]] + np.sqrt(d[indNP_NEL_A]**2 - np.sin(linkAngle[indNP_NEL_A])**2 * depthMax[linkTo[indNP_NEL_A]]**2)

    depthInit = np.real(depthInit)


    lower_bound = np.zeros(nPoints)
    upper_bound = np.asarray(depthMax, dtype=float).reshape(-1)
    depth = lsqnonlin(
        lambda candidate: etm(
            candidate, depthMax, linkAngle, linkTo, d
        ),
        np.asarray(depthInit, dtype=float).reshape(-1),
        lower_bound,
        upper_bound,
    ).reshape(1, -1)

    Q = np.tile(depth, (3, 1)) * v + np.tile(C, (nPoints, 1)).T

    return depth, Q
