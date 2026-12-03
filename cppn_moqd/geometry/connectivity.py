"""Connectivity checks of the decoded structure (connected material, periodic connections of the unit cell)."""
import numpy as np


def c_is_tri_connect_fast(simplices):
    """Same semantics as handle_constarints.c_is_tri_connect (do the edge-sharing triangles form a single connected component),
    implemented with scipy connected components. The original builds an n x n adjacency matrix + pure Python BFS, which takes
    seconds on mmg meshes (thousands of triangles); both give the same result on connected and disconnected cases (verified in a
    separate validation test). The template path still uses the original implementation."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.asarray(simplices, dtype=np.int64)
    n = len(cells)
    if n == 0:
        return False
    e = np.sort(np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]), axis=1)
    tri_id = np.tile(np.arange(n), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, tri_id = e[order], tri_id[order]
    same = np.all(e[1:] == e[:-1], axis=1)
    a, b = tri_id[:-1][same], tri_id[1:][same]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[0] == 1


class handle_constarints(object):

    def __init__(self):
        self.violate_num = 0

    def cal_violate_num(self, matrix, filtered_simplices):
        vio_num = 0
        if not self.c_is_tri_connect(filtered_simplices):
            vio_num += 1
        if not self.c_is_connect_all(matrix):
            vio_num += 1

        self.violate_num = vio_num

    def c_is_tri_connect(self, filtered_simplices):
        def build_adjacency_matrix(simplices):
            num_simplices = simplices.shape[0]
            adjacency_matrix = np.zeros((num_simplices, num_simplices), dtype=bool)
            # build a dict from edges to triangles
            edge_to_tri = {}
            for i, simplex in enumerate(simplices):
                for j in range(3):
                    # at most two per dict item
                    edge = tuple(sorted((simplex[j], simplex[(j + 1) % 3])))
                    if edge in edge_to_tri:
                        for neighbor in edge_to_tri[edge]:
                            adjacency_matrix[i, neighbor] = True
                            adjacency_matrix[neighbor, i] = True
                        edge_to_tri[edge].append(i)
                    else:
                        edge_to_tri[edge] = [i]
            # print(edge_to_tri)
            return adjacency_matrix

        def is_connected2(adjacency_matrix):
            num_simplices = adjacency_matrix.shape[0]
            if num_simplices == 0:
                return False
            visited = np.zeros(num_simplices, dtype=bool)
            stack = [0]  # use a stack to emulate the recursion
            visited[0] = True
            while stack:
                current = stack.pop()
                for neighbor in range(num_simplices):
                    if adjacency_matrix[current, neighbor] and not visited[neighbor]:
                        visited[neighbor] = True
                        stack.append(neighbor)
            return visited.all()

        adjacency_matrix = build_adjacency_matrix(filtered_simplices)
        connected = is_connected2(adjacency_matrix)
        return connected

    def c_is_connect_all(self, matrix2):
        flag = 0
        flag1 = 0
        flag2 = 0
        min_num = 1
        # print(matrix2)
        # if gen >= 1:
        #     min_num = 3
        rows, columns = matrix2.shape
        # check the top and bottom edges
        for j in range(columns):
            if (
                matrix2[0, j] == 1
                and matrix2[rows - 1, j] == 1
                or matrix2[0, j] + matrix2[rows - 1, j] == 1
            ):
                flag1 += 1

        if flag1 >= min_num:
            flag += 1
        # check the left and right edges
        for i in range(rows):
            if (
                matrix2[i, 0] == 1
                and matrix2[i, columns - 1] == 1
                or matrix2[i, 0] + matrix2[i, columns - 1] == 1
            ):
                flag2 += 1
        if flag2 >= min_num:
            flag += 1

        if flag == 2:
            return True

        return False
