import numpy as np
import matplotlib.pyplot as plt

def projectMesh(mesh3D, P):
    #  compute the projection of a mesh by the projective camera matrix P
    Q = np.reshape(mesh3D, (-1, 3), order="F") 
    q = projectPoints(Q, P)
    mesh2D = np.reshape(q,(mesh3D.shape[0], mesh3D.shape[1], 2),order="F")
    return mesh2D

def projectPoints(Q,P):
    # PROJECTPOINTS Project 3-D points through a 3-by-4 camera matrix.

    if Q.shape[-1] == 3:
        Q = np.concatenate((Q,np.ones(( Q.shape[0],1))),axis=-1)
    elif Q.shape[-1] != 4:
        ValueError('projectPoints:InvalidPoints', 'Q must contain 3-D or homogeneous 4-D column points.')

    qm =  Q @ P.T
    qm = qm[:, :2] / qm[:, 2:3]

    return qm



def plotMesh(mesh2D, *args, ax=None, **kwargs):
    mesh2D = np.asarray(mesh2D)

    if mesh2D.ndim != 3 or mesh2D.shape[2] != 2:
        raise ValueError(
            f"mesh2D must have shape (rows, columns, 2); got {mesh2D.shape}"
        )

    if ax is None:
        ax = plt.gca()

    x = mesh2D[:, :, 0]
    y = mesh2D[:, :, 1]

    # Keep mesh lines out of the legend.
    kwargs["label"] = "_nolegend_"

    handles = []

    # Plot row lines.
    for row in range(x.shape[0]):
        handles.extend(
            ax.plot(x[row, :], y[row, :], *args, **kwargs)
        )

    # Plot column lines.
    for column in range(x.shape[1]):
        handles.extend(
            ax.plot(x[:, column], y[:, column], *args, **kwargs)
        )

    return handles