import numpy as np 

def GTPSW_TPS_compute_KIDMat(P):

    ir = 1e-5
    st = 1.0
    l = P.shape[0]

    D = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2)

    D = D/st**2
    K = ir * np.eye(l)
    nz = D >= np.finfo(float).eps
    K[nz] = D[nz] * np.log(D[nz])/2

    return K

def GTPSW_TPS_compute_FDPMat(P):
    # GTPSW_TPS_COMPUTE_FDPMAT Build the linear TPS coefficient map.
    # F maps values at N two-dimensional control points to the N+3 radial
    # and affine coefficients of an interpolating thin-plate spline.
    K = GTPSW_TPS_compute_KIDMat(P)
    l = P.shape[0]
    Pt = np.concatenate((P, np.ones((l, 1))), axis=1)
    invK = np.linalg.inv(K)
    T1 = Pt.T @ invK
    T2 = np.linalg.inv(T1@Pt)@T1
    E = np.concatenate((invK @(np.eye(l) - Pt@T2), T2), axis=0)
    return E

def GTPSW_TPS_kernelize(P, Q):
    '''
    Inputs:
    - P [(l x 2) matrix]
    The source centres.

    - Q [(m x 2) matrix]
    The data point coordinates.

    - (opt) st [scalar]
    The squared stiffness parameter.
    Default: st = 1.

    Outputs:

    - W [(m x (l+3)) matrix] or (l+3)-column-vector
    The kernelized data points.
    A row corresponds to a point.
    '''

    st = 1.0
    l = P.shape[0]
    m = Q.shape[0]
    D = np.sum((Q[:, None, :] - P[None, :, :]) ** 2, axis=2)

    D = D/st**2
    W = np.zeros((m, l))
    nz = D >= np.finfo(float).eps
    W[nz] = D[nz] * np.log(D[nz])/2
    W = np.concatenate((W, Q, np.ones((m,1))), axis=1)

    return W