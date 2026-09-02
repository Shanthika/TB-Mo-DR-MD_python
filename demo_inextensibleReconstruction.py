import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from utils.inextensibleTemplateBounding import inextensibleTemplateBounding
from utils.surfaceOptimisation import surfaceOptimisation
from utils.loader import SceneData
from utils.tps import GTPSW_TPS_compute_FDPMat, GTPSW_TPS_kernelize
from utils.visualize import projectMesh, plotMesh
from scipy.interpolate import RectBivariateSpline


def demo_inextensibleReconstruction(scene: SceneData | None = None, show: bool = True) -> None:

    # bounds initialisation
    k = 225/585; # in mm/px
    corTerm = 1

    depth,linkTo,bounds3D,linkAngle = inextensibleTemplateBounding(k*scene.templateTemplatePoints, scene.rightTemplatePoints,scene.cameraRight, corTerm)

    depth, QTemplate = surfaceOptimisation(k*scene.templateTemplatePoints, scene.rightTemplatePoints,scene.cameraRight,depth,linkAngle,linkTo,corTerm)

    # design a regular mesh on the template
    gx = 20
    gy = 20

    x_template, y_template = np.meshgrid(
    np.linspace(1, scene.imTemplate.shape[1], gx),
    np.linspace(1, scene.imTemplate.shape[0], gy))


    # transfer to right images
    TPS = scene.rightTemplatePoints.T @ GTPSW_TPS_compute_FDPMat(scene.templateTemplatePoints).T
    W = GTPSW_TPS_kernelize(scene.templateTemplatePoints, np.column_stack((x_template.ravel(order="F"),y_template.ravel(order="F"))))

    xyRight = TPS @ W.T
    xyRight = np.reshape(xyRight.T,np.stack([gy,gx,2]))
    xRight = xyRight[:,:,0]
    yRight = xyRight[:,:,1]

    # template
    TPS = QTemplate @ GTPSW_TPS_compute_FDPMat(scene.templateTemplatePoints).T 
    W = GTPSW_TPS_kernelize(scene.templateTemplatePoints, np.column_stack((x_template.ravel(order="F"),y_template.ravel(order="F"))))

    xyz_template = TPS @ W.T
    xyz_template = np.reshape(xyz_template.T,np.stack([gy,gx,3]))

    az, ae = 40, 48

    light_source = LightSource(azdeg=30, altdeg=45)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    c = (0.9, 0.75, 0.2)
    x = xyz_template[:, :, 0]
    y = xyz_template[:, :, 1]
    z = xyz_template[:, :, 2]

    rows, cols = z.shape
    # Original parametric grid
    u = np.arange(rows)
    v = np.arange(cols)
    # Finer grid for smoother rendering
    u_smooth = np.linspace(0, rows - 1, rows * 5)
    v_smooth = np.linspace(0, cols - 1, cols * 5)

    x_smooth = RectBivariateSpline(u, v, x)(u_smooth, v_smooth)
    y_smooth = RectBivariateSpline(u, v, y)(u_smooth, v_smooth)
    z_smooth = RectBivariateSpline(u, v, z)(u_smooth, v_smooth)

    base_color = np.array([0.9, 0.75, 0.2])
    base_rgb = np.broadcast_to(base_color,z_smooth.shape + (3,))

    metal_colors = light_source.shade_rgb(base_rgb,z_smooth,blend_mode="overlay",vert_exag=1)

    ax.plot_surface(x_smooth,y_smooth,z_smooth,facecolors=metal_colors,edgecolor="none",alpha=0.2,shade=False,antialiased=True,rcount=x_smooth.shape[0],ccount=x_smooth.shape[1])

    ax.plot(QTemplate[0, :],QTemplate[1, :],QTemplate[2, :],linestyle="none",marker="o",markersize=4,markeredgecolor=(0.9, 0.9, 0.9),markerfacecolor="none",markeredgewidth=1)
    ax.plot(QTemplate[0, :],QTemplate[1, :],QTemplate[2, :],linestyle="none",marker=".",markersize=5,color=(0.1, 0.1, 0.1))

    ax.plot(xyz_template[0, 0, 0],xyz_template[0, 0, 1],xyz_template[0, 0, 2],"r.",markersize=5)
    ax.plot(xyz_template[-1, 0, 0],xyz_template[-1, 0, 1],xyz_template[-1, 0, 2],"g.",markersize=5)
    ax.plot(xyz_template[0, -1, 0],xyz_template[0, -1, 1],xyz_template[0, -1, 2],"c.",markersize=5)


    ax.view_init(elev=ae, azim=az)
    ax.set_title("Template-based reconstruction")
    ax.set_axis_off()
    # Approximate MATLAB's "axis equal" for a 3D plot.
    all_x = np.concatenate((x.ravel(), QTemplate[0, :]))
    all_y = np.concatenate((y.ravel(), QTemplate[1, :]))
    all_z = np.concatenate((z.ravel(), QTemplate[2, :]))
    ax.set_box_aspect((np.ptp(all_x),np.ptp(all_y),np.ptp(all_z)))

    plt.show()

    mRight = projectMesh(xyz_template,scene.cameraRight[0][0][3] )

    plt.figure()
    plt.imshow(scene.imRight)

    plt.title("Right image")

    plt.plot(scene.rightTemplatePoints[:, 0],scene.rightTemplatePoints[:, 1],"r.",markersize=10,label="Feature points mapped to the template")

    plt.legend()
    plt.show()


    plt.figure()
    plt.imshow(scene.imTemplate)
    plt.title("Right image")

    plt.plot(scene.templateTemplatePoints[:, 0],scene.templateTemplatePoints[:, 1],"r.",markersize=10,label="Feature points mapped to the image of the smooth deformed paper sheet")

    plt.legend()
    plt.show()
    fig, ax = plt.subplots()

    # If displaying the image:
    ax.imshow(scene.imRight)

    surfaceMesh = np.stack((xRight, yRight), axis=2)

    plotMesh(surfaceMesh, "k", ax=ax)

    ax.plot([xRight[0, 0]],[yRight[0, 0]],"r.",markersize=6,label="_nolegend_")
    ax.plot([xRight[-1, 0]],[yRight[-1, 0]],"g.",markersize=6,label="_nolegend_")
    ax.plot([xRight[0, -1]],[yRight[0, -1]],"c.",markersize=6,label="_nolegend_")

    plotMesh(mRight,ax=ax,color=(0.1, 0.1, 0.1),linewidth=3)
    plotMesh(mRight,ax=ax,color=(0.9, 0.9, 0.9),linewidth=1.5)

    ax.plot(scene.rightTemplatePoints[:, 0],scene.rightTemplatePoints[:, 1],marker="o",linestyle="none",markersize=4,markeredgecolor=(0.9, 0.9, 0.9),markerfacecolor="none",markeredgewidth=1,label="_nolegend_")

    ax.plot(scene.rightTemplatePoints[:, 0],scene.rightTemplatePoints[:, 1],marker=".",linestyle="none",markersize=6,color=(0.1, 0.1, 0.1),label="_nolegend_")

    ax.set_title("Right image")
    plt.show()