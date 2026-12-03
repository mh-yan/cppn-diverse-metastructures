"""Level-set contour of the CPPN field on the point cloud, and the triangulation of the material region."""

import numpy as np


def triangulation(shapex, shapey):
    num_point_x = 2 * shapex + 1
    num_point_y = 2 * shapey + 1
    # num_squares_x = int((shapex - 1) / 2)
    # num_squares_y = int((shapey - 1) / 2)
    num_squares = int(shapex * shapey)
    Tri = np.zeros((num_squares * 8, 3))
    Index = np.zeros((num_point_y, num_point_x))
    n = 0
    k = 0
    for i in range(num_point_y):
        for j in range(num_point_x):
            Index[i, j] = n
            n += 1
    for ii in range(shapey):
        for jj in range(shapex):
            # i,j is the index of point which is the left top of the square
            i = ii * 2
            j = jj * 2

            # ====================draw the triangles
            Tri[k, :] = [Index[i, j], Index[i + 1, j], Index[i, j + 1]]
            Tri[k + 1, :] = [Index[i + 1, j], Index[i + 1, j + 1], Index[i, j + 1]]
            Tri[k + 2, :] = [Index[i, j + 1], Index[i + 1, j + 1], Index[i + 1, j + 2]]
            Tri[k + 3, :] = [Index[i, j + 2], Index[i, j + 1], Index[i + 1, j + 2]]
            Tri[k + 4, :] = [Index[i + 1, j], Index[i + 2, j], Index[i + 2, j + 1]]
            Tri[k + 5, :] = [Index[i + 1, j], Index[i + 2, j + 1], Index[i + 1, j + 1]]
            Tri[k + 6, :] = [
                Index[i + 1, j + 1],
                Index[i + 2, j + 1],
                Index[i + 1, j + 2],
            ]
            Tri[k + 7, :] = [
                Index[i + 2, j + 1],
                Index[i + 2, j + 2],
                Index[i + 1, j + 2],
            ]
            k += 8
    return Tri


def find_contour(a, thresh, pcd, shapex, shapey, pcdtype):
    X = pcd[:, 0].reshape(a.shape[0], a.shape[1]).copy()  # horizontal first, then vertical
    Y = pcd[:, 1].reshape(a.shape[0], a.shape[1]).copy()
    Index = np.zeros((a.shape[0], a.shape[1]))
    Cat = (a > thresh) + 1
    # create index horizontal first, then vertical
    n = 0  # point
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            Index[i, j] = n
            n += 1

    new_a = np.copy(a)
    new_a[a > thresh] = 1
    new_a[a < thresh] = -1
    l = new_a[:, 0:-2]
    r = new_a[:, 2:]
    t = new_a[0:-2, :]
    b = new_a[2:, :]
    flag_x = t * b
    flag_y = l * r
    k = 0
    a = a - thresh
    min_r = 0.1
    max_r = 0.9
    # 0.3,0.7
    is_contour = 0 if pcdtype == "parallel" else 1
    # ii,jj is the index of square
    if pcdtype == "parallel":
        return Index, X, Y, Cat
    for ii in range(shapey):
        for jj in range(shapex):

            # i,j is the index of point which is the left top of the square
            i = ii * 2
            j = jj * 2

            # compute the actual x, y of i, j
            if flag_y[i, j] == -1:
                rho = np.abs(a[i, j]) / (np.abs(a[i, j]) + np.abs(a[i, j + 2]))
                rho = min(max_r, max(min_r, rho))
                if np.isnan(rho).any():
                    print(
                        "flag_y[i, j]",
                        np.abs(a[i, j]),
                        np.abs(a[i, j]),
                        np.abs(a[i + 2, j]),
                    )

                X[i, j + 1] = (1 - rho) * X[i, j] + rho * X[i, j + 2]
                Y[i, j + 1] = (1 - rho) * Y[i, j] + rho * Y[i, j + 2]
                Cat[i, j + 1] = 0 if is_contour == 1 else Cat[i, j + 1]

            if flag_y[i + 2, j] == -1:
                rho = np.abs(a[i + 2, j]) / (
                        np.abs(a[i + 2, j]) + np.abs(a[i + 2, j + 2])
                )
                rho = min(max_r, max(min_r, rho))

                if np.isnan(rho).any():
                    print(
                        "flag_y[i, j + 2]",
                        abs(a[i, j + 2]),
                        abs(a[i, j + 2]),
                        abs(a[i + 2, j + 2]),
                    )

                X[i + 2, j + 1] = (1 - rho) * X[i + 2, j] + rho * X[i + 2, j + 2]
                Y[i + 2, j + 1] = (1 - rho) * Y[i + 2, j] + rho * Y[i + 2, j + 2]
                Cat[i + 2, j + 1] = 0 if is_contour == 1 else Cat[i + 2, j + 1]

            if flag_x[i, j] == -1:
                rho = np.abs(a[i, j]) / (np.abs(a[i, j]) + np.abs(a[i + 2, j]))
                rho = min(max_r, max(min_r, rho))

                if np.isnan(rho).any():
                    print(" flag_x[i, j]", abs(a[i, j]), abs(a[i, j]), abs(a[i, j + 2]))

                X[i + 1, j] = (1 - rho) * X[i, j] + rho * X[i + 2, j]
                Y[i + 1, j] = (1 - rho) * Y[i, j] + rho * Y[i + 2, j]
                Cat[i + 1, j] = 0 if is_contour == 1 else Cat[i + 1, j]

            if flag_x[i, j + 2] == -1:
                rho = np.abs(a[i, j + 2]) / (
                        np.abs(a[i, j + 2]) + np.abs(a[i + 2, j + 2])
                )
                rho = min(max_r, max(min_r, rho))

                if np.isnan(rho).any():
                    print(
                        "flag_x[i + 2, j]",
                        abs(a[i + 2, j]),
                        abs(a[i + 2, j]),
                        abs(a[i + 2, j + 2]),
                    )
                X[i + 1, j + 2] = (1 - rho) * X[i, j + 2] + rho * X[i + 2, j + 2]
                Y[i + 1, j + 2] = (1 - rho) * Y[i, j + 2] + rho * Y[i + 2, j + 2]
                Cat[i + 1, j + 2] = 0 if is_contour == 1 else Cat[i + 1, j + 2]

            if Cat[i, j + 1] + Cat[i + 2, j + 1] == 0:  # top and bottom are boundary points
                X[i + 1, j + 1] = (X[i, j + 1] + X[i + 2, j + 1]) * 0.5
                Y[i + 1, j + 1] = (Y[i, j + 1] + Y[i + 2, j + 1]) * 0.5
                Cat[i + 1, j + 1] = 0 if is_contour == 1 else Cat[i + 1, j + 1]

            if Cat[i + 1, j] + Cat[i + 1, j + 2] == 0:
                X[i + 1, j + 1] = (X[i + 1, j] + X[i + 1, j + 2]) * 0.5
                Y[i + 1, j + 1] = (Y[i + 1, j] + Y[i + 1, j + 2]) * 0.5
                Cat[i + 1, j + 1] = 0 if is_contour == 1 else Cat[i + 1, j + 1]

    if np.isnan(X).any():
        print("x nan")
    if np.isnan(Y).any():
        print("y nan")
    return Index, X, Y, Cat


def get_outside_Tri(Tri, index_x_y_cat):
    outside_tri = []
    for i, tri in enumerate(Tri):
        flag = 0
        for node in tri:
            # Todo map the index back
            if index_x_y_cat[int(node), -1] == 1:
                # flag=1
                # break
                outside_tri.append(tri)
                break
        # if flag==0:
        # outside_tri.append(tri)
    return outside_tri


    # plt.figure(figsize=(6, 6))
    # plt.scatter(
    #     pcd[:, 0],
    #     pcd[:, 1],
    #     c=[132 / 255, 124 / 255, 107 / 255],
    #     edgecolors="black",
    #     linewidths=1,
    #     s=20,
    # )


            # if len(contour_points) != 0:
            #     plt.scatter(
            #         contour_points[:, 0],
            #         contour_points[:, 1],
            #         c=[255 / 255, 28 / 255, 49 / 255],
            #         edgecolors="black",
            #         linewidths=1,
            #         s=20,
            #     )
            #     plt.gca().set_axis_off()
            #     plt.show()
            #     plt.savefig(f".{to_path}_{f1}_{f2}_pcd.png", transparent=True)
            #     plt.close()
