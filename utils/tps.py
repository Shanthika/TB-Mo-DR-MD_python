import numpy as np 

def tpsKernel(r2):

    u = np.zeros_like(r2) # 80,80
    nonzero = r2 > 0
    u[nonzero] = r2[nonzero] * np.log(r2[nonzero])
    return u

def GTPSW_TPS_compute_FDPMat(controlPoints):
    # GTPSW_TPS_COMPUTE_FDPMAT Build the linear TPS coefficient map.
    # F maps values at N two-dimensional control points to the N+3 radial
    # and affine coefficients of an interpolating thin-plate spline.
    n = controlPoints.shape[0]
    differences = controlPoints[:, None, :] - controlPoints[None, :, :]
    r2 = np.sum(differences**2, axis=2)
    K = tpsKernel(r2) 
    P = np.concatenate((np.ones((n,1)), controlPoints), axis=1)
    A = np.block([[K,   P],[P.T, np.zeros((3, 3))]])
    b = np.vstack((np.eye(n), np.zeros((3, n))))
    F = np.linalg.solve(A, b)
    # F = np.linalg.lstsq(A, b, rcond=None)[0] also try this
    return F 
    
def GTPSW_TPS_kernelize(controlPoints, queryPoints):
    #GTPSW_TPS_KERNELIZE Evaluate TPS radial and affine basis functions.

    # dx = queryPoints[:, 0, None] - controlPoints[None, :, 0]
    # dy = queryPoints[:, 1, None] - controlPoints[None, :, 1]
    # r2 = dx**2 + dy**2
    differences = queryPoints[:, None, :] - controlPoints[None, :, :]
    r2 = np.sum(differences**2, axis=2)

    U = np.zeros_like(r2) # 400, 80,80
    nonzero = r2 > 0
    U[nonzero] = r2[nonzero] * np.log(r2[nonzero])
    W = np.concatenate((U, np.ones((queryPoints.shape[0],1)), queryPoints),axis=1)

    return W