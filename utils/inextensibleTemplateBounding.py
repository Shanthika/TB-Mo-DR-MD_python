import numpy as np 
from scipy.spatial.distance import pdist, squareform

def inextensibleTemplateBounding(pointsTemplate,pointsImage,camera,noiseLevelMax):
    '''
    pointsTemplate: Nx2 
    pointsImage: Nx2
    camera: P=[M|p4]; 3x4

    '''

    nPoints = pointsTemplate.shape[0]
    inp_3D = np.concatenate((pointsTemplate, np.zeros((nPoints, 1))), axis=1) # Nx3
    D = squareform(pdist(inp_3D)) + noiseLevelMax
    

    camera = camera[0][0][3] 
    iM = np.linalg.inv(camera[:,:3])
    # camera center C = -M_inv p4
    C = -iM@camera[:,-1]
    v = iM@np.concatenate((pointsImage.T, np.ones((1, nPoints))),axis=0) # view vector: 3xN
    v = v / np.linalg.norm(v, axis=0, keepdims=True) 


    tiled = np.tile(v.T.reshape(1, nPoints, 3), (nPoints, 1, 1))
    alphA = np.arccos(np.sum(tiled * np.transpose(tiled, (1, 0, 2)), axis=2))
    alphA[np.eye(nPoints)==1] = np.nan
    values = D / np.sin(alphA)
    depth = np.nanmin(values, axis=0)
    linkTo = np.nanargmin(values, axis=0)   # zero-based row indices

    c = 1

    while c:
        c = 0 
        nth = np.sort(depth)
        ind = np.argsort(depth)

        for i in ind:
            
            depthTilde = D[i,:] / np.sin(alphA[i,:])
            # test the distance
            ind_update = depth[i] < D[i,:] / np.tan(alphA[i,:])
            ind_update[i] = False #the point bound is not updated

            
            depthTilde[ind_update] = depth[i]*np.cos(alphA[i,ind_update]) + np.sqrt(D[i,ind_update]**2 - depth[i]**2 * np.sin(alphA[i,ind_update])**2)


            if (np.max(np.abs(np.sqrt((np.cos(alphA[i,ind_update])*depth[i] - depthTilde[ind_update])**2 + (np.sin(alphA[i,ind_update])*depth[i])**2) - D[i,ind_update])) > 1e-5): # threshold is set lower than matlab code
                raise ValueError("Distance computation error exceeds tolerance.")


            # [depth,ac] = min([depth;depthTilde]);
            values = np.vstack((depth, depthTilde))
            depth = np.nanmin(values, axis=0)
            ac = np.nanargmin(values, axis=0) 

            linkTo[ac==1] = i # the bounds are updated thanks to the ith point
            # % continue if changements
            # if ~isempty(find(ac==2,1))
            if np.any(ac == 1):
                c=1


    bounds3D = np.tile(depth, (3, 1)) * v + np.tile(C, ( nPoints,1)).T 

    # linkAngle = alphA(sub2ind([nPoints nPoints],1:nPoints,linkTo));
    linkAngle = alphA[np.arange(nPoints), linkTo]



    return depth,linkTo,bounds3D,linkAngle