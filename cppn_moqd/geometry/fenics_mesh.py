"""Conversion of a triangulation into a FEniCS (dolfin) mesh."""
# from dolfin import Mesh, Point, cpp,plot
import matplotlib.pyplot as plt
from dolfin import *
import numpy as np
import random


# # usage example
# file_path = "path/to/your/mesh.txt"
# prefix_to_find = "8 outside_tri"
def read_custom_txt_mesh(points, outside_tri):
    # extract node and cell information
    num_nodes = points.shape[0]
    num_triangles = len(outside_tri)
    nodes = [Point(float(data[1]), float(data[2])) for data in points]
    triangles = [list(map(int, data)) for data in outside_tri]

    # find the indices of all nodes used by the triangles
    used_indices = set()
    for triangle in triangles:
        used_indices.update(triangle)

    # build a dict mapping old node indices to new node indices
    old_to_new_indices = {}
    filtered_nodes = []
    new_index = 0
    for old_index, node in enumerate(nodes):
        if old_index in used_indices:
            filtered_nodes.append(node)
            old_to_new_indices[old_index] = new_index
            new_index += 1

    # update the node indices in the triangle list
    filtered_triangles = [
        [old_to_new_indices[idx] for idx in triangle] for triangle in triangles
    ]

    match_index = None
    # create the DOLFIN mesh object
    mesh = Mesh()
    filtered_nodes = np.array(filtered_nodes)
    # add the nodes
    editor = MeshEditor()
    editor.open(mesh, "triangle", 2, 2)
    editor.init_vertices(filtered_nodes.shape[0])
    editor.init_cells(num_triangles)

    for i, point in enumerate(filtered_nodes):
        editor.add_vertex(i, point)

    # # add the cells
    for i, triangle in enumerate(filtered_triangles):
        editor.add_cell(i, triangle)

    # finish the mesh initialization
    editor.close()

    return mesh


def getmesh(points, outside_tri, pcdtype=None, test_mode=False):
    mesh = read_custom_txt_mesh((points + 1) / 2.0, outside_tri)
    # mesh = read_custom_txt_mesh(points, outside_tri)
    if test_mode == True:
        plt.figure()
        plot(mesh)
        nums = random.random()
        plt.savefig(f"./mesh/mesh{nums}.png")
        plt.close()
    return mesh
