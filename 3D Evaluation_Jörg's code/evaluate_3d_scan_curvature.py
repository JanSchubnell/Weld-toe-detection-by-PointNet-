import pandas as pd
import numpy as np
import open3d as o3d
import copy
import matplotlib as mpl
from scipy import interpolate
from utils import *


def calculate_surface_curvature(pcd, radius=5.0, max_nn=10):
    """
    calculates the curvature of ervery point in a point cloud.

    Args:
        pcd (open3D point cloud): 3D point cloud.
        radius (float): Radius in which .
        smoothing (float): Smoothing factor, higher values, smoother curves.

    Returns:
        tck (tuple): Spline parameters (knots, coefficients, degree).
        u (numpy.ndarray): Parameter values of the input points along spline.
    """
    pcd_n = copy.deepcopy(pcd)
    pcd_n.estimate_covariances(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius,
                                                          max_nn=max_nn)
        )
    covs = np.asarray(pcd_n.covariances)
    vals, vecs = np.linalg.eig(covs)
    curvature = np.min(vals, axis=1)/np.sum(vals, axis=1)
    return curvature, vals, vecs


def unit_vector(vector):
    """ Returns the unit vector of the vector.  """
    return vector / np.linalg.norm(vector)


def angle_between(v1, v2):
    """ Returns the angle in radians between vectors 'v1' and 'v2': """
    arr = []
    print('dimensions: ', v1.shape, v2.shape)
    for i in range(0, len(v1)):
        arr.append(np.arccos(np.clip(np.dot(unit_vector(v1[i]), unit_vector(v2[i])), -1.0, 1.0)))
    return np.array(arr)


def plot_plane(inp_val):
    coord = inp_val[1]
    inp = [[coord[0], coord[2]],
            [coord[0], coord[3]],
            [coord[1], coord[2]],
            [coord[1], coord[3]]]
    a = inp_val[0][0]
    b = inp_val[0][1]
    c = inp_val[0][2]
    d = inp_val[0][3]
    pts = []
    for val in inp:
        y = (-d-a*val[0]-c*val[1])/b
        pts.append([val[0], y, val[1]])
    pts = np.array(pts)
    # print(pts)
    # Create a mesh from the points
    mesh = o3d.geometry.TriangleMesh()
    # Add vertices (the four points)
    mesh.vertices = o3d.utility.Vector3dVector(pts)
    # Define the two triangles that make up the plane
    triangles = np.array([[0, 1, 2],  # Triangle 1 (Point 1, Point 2, Point 3)
                        [3, 2, 1]]) # Triangle 2 (Point 1, Point 3, Point 4
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    # Optionally, you can assign colors to the plane
    mesh.paint_uniform_color([0.2, 0.2, 0.2])  # light grey color
    vis.add_geometry(mesh)

def gather_planes(detected_planes):
    planes = []
    # gather planes for later use
    for w, plane in detected_planes:
        # determine min and max coordinates for plotting of plane
        x_min = min(plane[:, 0])
        x_max = max(plane[:, 0])
        z_min = min(plane[:, 2])
        z_max = max(plane[:, 2])
        pln_coord = [x_min, x_max, z_min, z_max]
        # plane parameters
        # a = w[0]
        # b = w[1]
        # c = w[2]
        # d = w[3]
        planes.append([w, pln_coord])

    return planes


# --- set relevant constants fir evaluation --- 
# Downsample the point cloud by spec. voxel size (dist. bet. points)
DOWNSAMPLE = True
# Small voxel size, e.g. 0.001 leads to no reduction
DOWNSAMPLE_SIZE = 0.2
# Non-intelligent point cloud reduction
# 1: no reduction | 2: Keep only every 2nd point | etc.
PC_REDUCT = 1
# Assumed points in weld toe notch by radius
FILTER_RADIUS = 1.0
# Maximum resolution in mm of Scan
RESOLUTION = 0.01
# Number of points to derive curvature
POINTS_FOR_CURVATURE = 50 # for labeling
POINTS_FOR_CURVATURE = 20
# Number of points to derive normals
POINTS_FOR_NORMALS = 30
# Number of RANSAC planes to consider
NO_RANSAC_PLANES = 2  # for labeling
NO_RANSAC_PLANES = 2
# Allowable distance between plane and nodes
ALLOW_DIST = 0.5

# --- read point data into dataframe ---
print('Loading point cloud')
# if True read stl-file, otherwise inp-file
stl = True
labeling = True

# if stl:
#     # mesh = o3d.io.read_triangle_mesh("./stl_files/V5_5_1.stl")
#     mesh = o3d.io.read_triangle_mesh("./stl_files/P47_crop.stl")
#     # mesh = o3d.io.read_triangle_mesh("./stl_files/Kreuzprobe_klein_20221205.stl")

#     # extract point cloud from mesh
#     point_cloud = np.asarray(mesh.vertices)
#     # since every triangle has its own points,
#     # double or triple points lie on the same position
#     # remove them
#     new = [list(i) for i in point_cloud]
#     point_cloud = np.unique(point_cloud, axis=0)

#     '''
#     # point cloud resampling
#     pointcloud = mesh.sample_points_poisson_disk(1000000)
#     pointcloud = mesh.sample_points_uniformly(num_vertices)
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(pointcloud)
#     # o3d.visualization.draw_geometries([point_cloud])
#     '''

# else:
#     labels = ['node', 'x', 'y', 'z']
#     # df = pd.read_csv("./inp_files/ID_301_Pos270_Netz_ausgerichtet.inp", names=labels)
#     # df = pd.read_csv("./inp_files/Kehlnaht.inp", names=labels)
#     df = pd.read_csv("./inp_files/V08K-S2.inp", names=labels)
#     # transform dataframe to numpy
#     point_cloud = np.array(df.drop(columns='node'))

if labeling:
    filename = "cc_v1_specimen1_section1"
    point_cloud = np.loadtxt(filename+'.txt')
    point_cloud = point_cloud[:, :3]

    print(min(point_cloud[:, 0]), max(point_cloud[:, 0]))
    # filter point cloud
    # Create a mask for the third column
    mask = point_cloud[:, 0] < 27
    # Filter the array using the mask
    point_cloud = point_cloud[mask]
    print(min(point_cloud[:, 0]), max(point_cloud[:, 0]))

# --- point cloud reduction. Keep only every nth point ---
print('Number of points in point cloud: ', len(point_cloud))
if PC_REDUCT > 1:
    point_cloud = point_cloud[::PC_REDUCT]
    print('Reduced number of points in point cloud: : ', len(point_cloud))


# --- Create open3D point cloud and downsample if needed --- 
print('Create point cloud from points')
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(point_cloud)


# --- Downsample input pointcloud with a given voxel size ---
if DOWNSAMPLE:
    pcd = pcd.voxel_down_sample(voxel_size=DOWNSAMPLE_SIZE)
    print("Downsample to no. of points: ", len(pcd.points))


# --- RANSAC of surfaces ---
print('Identify surfaces with RANSAC')
detected_planes = DetectMultiPlanes(point_cloud,
                                    min_ratio=0.05,
                                    threshold=0.2,
                                    iterations=20000)
print('Detected number of planes: ', len(detected_planes))
planes = gather_planes(detected_planes)
print('Detected number of planes: ', len(planes))

np.savetxt('planes.txt', planes[0][0])

# --- Calculate normals ---
print('Estimate normals')
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=FILTER_RADIUS,
                                                      max_nn=POINTS_FOR_NORMALS)
    )
# Make normals consistent
pcd.orient_normals_consistent_tangent_plane(k=30)


# --- Calculate curvature and radii for all points ---
print('Calculate curvature and radius')
curvature, vals, vecs = calculate_surface_curvature(pcd,
                                                    radius=FILTER_RADIUS,
                                                    max_nn=POINTS_FOR_CURVATURE,
                                                    )
# print('min and max curvature: ', max(curvature), min(curvature))
# transform curvature into radius with unit mm
radius = 1/(curvature*1000.)


# --- Colormap for nice plots ---
viridis = mpl.colormaps['viridis']
# apply color map
COLOR_MOD = FILTER_RADIUS  # Radii with radii < the value will be displayed
color_curve = viridis(radius/COLOR_MOD)


# --- Assign color to point cloud and drop transparency ---
pcd.colors = o3d.utility.Vector3dVector(np.asarray(color_curve)[:, [0, 1, 2]])


# --- create visualizer and window ---
vis = o3d.visualization.Visualizer()
vis.create_window(height=1000, width=2000)
# plot original point cloud
vis.add_geometry(pcd)
# plot planes
for i, plane in enumerate(planes):
    if i >= NO_RANSAC_PLANES:
        break
    plot_plane(plane)
vis.run()
vis.destroy_window()


# --- First step done ---
# --- Printing of points and surfaces ---
# --- First step done ---


# plot voxels. Use "n" to show normals
# o3d.visualization.draw_geometries_with_editing([pcd])

# --- Create numpy array with normals and radius ---
data = np.hstack((np.asarray(pcd.points),
                  np.asarray(pcd.normals),
                  np.array([radius]).T))


# # --- Filter data to only keep points with a small radius ---
# data = data[data[:, 6] < FILTER_RADIUS]


# --- Create array to save labeled to ---
data[:, 3:6] = 0
data_labeled = data


# --- Cycle through defined number of planes to label ---
i = 0
for plane in planes:
    # calculate distances between RANSAC planes and points
    if i >= NO_RANSAC_PLANES:
        break
    distances = distance_points_to_plane(plane[0], data_labeled[:, :3])
    data_labeled = np.hstack((data_labeled, distances[np.newaxis].T))
    i = i+1


# --- Create a boolean mask for filtering ---
cond1 = data_labeled[:, 6] < FILTER_RADIUS
if NO_RANSAC_PLANES == 2:
    cond2 = data_labeled[:, 7] < ALLOW_DIST
    cond3 = data_labeled[:, 8] < ALLOW_DIST
    # Set column 7 to 1 based on the conditions
    data_labeled[:, 6] = np.where((cond1 & cond2) | (cond1 & cond3), 1, data_labeled[:, 6])
    data_labeled[:, 6] = np.where(data_labeled[:, 6] != 1, 0, data_labeled[:, 6])
    # remove distances - not needed anymore
    data = data_labeled[:, :7]
    print(data[0])
if NO_RANSAC_PLANES == 1:
    cond2 = data_labeled[:, 7] < ALLOW_DIST
    # Set column 7 to 1 based on the conditions
    data_labeled[:, 6] = np.where((cond1 & cond2), 1, data_labeled[:, 6])
    data_labeled[:, 6] = np.where(data_labeled[:, 6] != 1, 0, data_labeled[:, 6])
    # remove distances - not needed anymore
    data = data_labeled[:, :7]
    print(data[0])

# --- Filter data to keep only points close to the RANSAC-plane and with small radii ---
data = data[data[:, 6] == 1]
print('data length: ', len(data))

# --- Create new point cloud with only weld toe radii ---
pcd2 = o3d.geometry.PointCloud()


# print("Statistical oulier removal")
# cl, ind = pcd2.remove_statistical_outlier(nb_neighbors=30,
#                                           std_ratio=0.5)
# # only keep inliners
# data = data[ind]
# print('data length after outlier removal: ', len(data))


# --- assign points to the point cloud ---
pcd2.points = o3d.utility.Vector3dVector(data[:, [0, 1, 2]])


# --- Identify connected regions ---
labels = np.array(pcd2.cluster_dbscan(eps=RESOLUTION*50, min_points=10))  # 100 for labeling
print('Number of differnt labels identified: ', len(labels))


# --- Get the number of identified connecting objects ---
max_label = labels.max()
print('Number of lables: ', max_label)


# --- Color the objects and plot them ---
colors = viridis(labels / (max_label if max_label > 0 else 1))
colors[labels < 0] = 0
pcd2.colors = o3d.utility.Vector3dVector(np.asarray(colors[:, [0, 1, 2]]))
print('Number of colors and points: ', len(colors), len(data[:, [0, 1, 2]]))
o3d.visualization.draw_geometries_with_editing([pcd2])


# --- Add labels to data ---
data = np.hstack((data,
                 labels[np.newaxis].T))
# remove every row where the label is not assigned to the first 2 clusters
np.savetxt('tmp.txt', data)

# --- Sort the labels according to the number of nodes ---
# Count label occurences
unique_values, counts = np.unique(data[:, 7], return_counts=True)
# Combine unique values and counts into a single 2D array
merged_array = np.column_stack((unique_values, counts))
# Sort the array by counts (second column) in descending order
sorted_array = merged_array[merged_array[:, 1].argsort()[::-1]]
# print('Sorted labels: ', sorted_array)


# --- Create a mask for rows that contain both 0 and 1 ---
mask = np.logical_or(data[:, 7] == sorted_array[0][0],
                     data[:, 7] == sorted_array[1][0])
# Filter the array using the mask
data = data[mask]


# --- combine arrays to have a labbeld array of all points ---
# only keep the first 7 entries
data_labeled = data_labeled[:, :7]
data_labeled[:, 6] = 0
# Iterate through the small array and check the first three columns
for i in range(data.shape[0]):
    # Create a boolean mask for matching rows
    mask = np.all(data_labeled[:, :3] == data[i, :3], axis=1)
    # Set the 7th column in the combined array to 1 where the condition is met
    data_labeled[mask, 6] = 1  # Set to 1 where the first three entries match

if labeling:
    np.savetxt(filename+'_bg.txt', data_labeled)


np.savetxt('pc_extract.txt', data[data[:, 7] == 0])

# --- Create new point cloud with identified weld toe radii ---
pcd3 = o3d.geometry.PointCloud()

# create visualizer and window.
vis = o3d.visualization.Visualizer()
vis.create_window(height=1000, width=2000)

# --- create bounding box for clusters ---
for i in range(0, 2):  # len(labels)
    data_crop = data[data[:, 7] == i]
    # check that at least 3 nodes are within one label
    if len(data_crop) > 3:
        print('label: ', i)
        # assign points to the point cloud
        pcd3.points = o3d.utility.Vector3dVector(data_crop[:, [0, 1, 2]])
        o3d.visualization.draw_geometries_with_editing([pcd2])

        # # reduce point cloud to simplify the interpolation
        # print(pcd3)
        # pcd3 = pcd3.voxel_down_sample(voxel_size=0.25)
        # print(pcd3)
        # pcd3.paint_uniform_color([1, 1, 0.5])
        # vis.get_render_option().point_size = 5
        vis.add_geometry(pcd3)

        # -- define and plot bounding box --
        bb = pcd3.get_minimal_oriented_bounding_box()
        bb.color = [0.2, 0.4, 0.8]
        vis.add_geometry(bb)
        indices = np.where(bb.extent == bb.extent.max())
        # get rotation matrix of bound. box for orientation
        rot_mat = bb.R

# plot RANSAC plane
# vis.add_geometry(mesh)
opt = vis.get_render_option()
opt.show_coordinate_frame = True
opt.background_color = np.asarray([0.5, 0.5, 0.5])

vis.run()

