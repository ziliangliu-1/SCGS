import numpy as np
from scipy.linalg import svd
from src.optimize.jacobs import compute_delta_T_jacobian_from_matrix, J_L2proj, J_proj2pc, compute_finterp_jacobian_from_matrix,J_proj2pc_pinhole
from src.optimize.mse3 import SE3_exp
from src.optimize.interp_by_se3 import pose_interpolation_with_gradient


def _cond_number_svd(matrix):
    """使用SVD计算条件数"""
    try:
        # 计算奇异值
        singular_values = svd(matrix, compute_uv=False)
        
        # 过滤接近零的奇异值
        tolerance = 1e-12
        valid_sv = singular_values[singular_values > tolerance]
        
        if len(valid_sv) == 0:
            return np.inf
        
        return valid_sv[0] / valid_sv[-1]  # max/min
    except np.linalg.LinAlgError:
        return np.inf

def condition_number_eig(H):
    """
    通过特征值分解计算GN海赛矩阵的条件数
    
    
    Returns:
        condition_number: 条件数
    """
    # eigenvalues = eigvals(H)
    # print(eigenvalues)
    return _cond_number_svd(H)

def update_GN_singleview(
    camera,
    source_points, 
    target_points,
    T_b2c, 
    T_w2b,
    p_w,
    delta_T=None):
    if delta_T is None:
        delta_T = np.eye(4)

    current_cost=0.5 * np.sum((source_points-target_points)**2)
    print(f"Cost = {current_cost:.6f}")


    H = np.zeros((6, 6))
    b = np.zeros((6, 1))

    n_points = len(source_points)

    dL_de = J_L2proj(source_points,target_points)
    de_dpc = J_proj2pc(
        source_points,
        camera.camera_intrin_common_origin_.cx,
        camera.camera_intrin_common_origin_.cy,
        camera.camera_intrin_common_.width,
        camera.camera_intrin_cylinder_.hfov,
        camera.camera_intrin_cylinder_.cylinder_radius
        )
    dpc_dT=compute_delta_T_jacobian_from_matrix(
        T_b2c,
        T_w2b,
        delta_T,
        p_w
    )
    
    for i in range(n_points):
        # print(dL_de[i].shape)
        point_jacobian = de_dpc[i] @ (1*dpc_dT[i])  # (2,6)
        # print(point_jacobian.shape)
        H += point_jacobian.T @ point_jacobian
        b += point_jacobian.T @ dL_de[i].T

    print('H condition number',condition_number_eig(H))

    delta_xi = np.linalg.solve(H, -b)
    delta_update_T = SE3_exp(delta_xi[:, 0])
    # print(delta_update_T)
    # print(delta_T)

    new_T = delta_update_T @ delta_T
    # print(new_T)

    return new_T


def update_GN_multiview(
    camera,
    source_points_list, 
    target_points_list,
    T_b2c_list, 
    T_w2b_list,
    p_w_list,
    delta_T=None):
    if delta_T is None:
        delta_T = np.eye(4)

    H = np.zeros((6, 6))
    b = np.zeros((6, 1))
    cost_all = []
    for source_points, target_points, T_b2c, T_w2b, p_w in zip(
        source_points_list, 
        target_points_list, 
        T_b2c_list, 
        T_w2b_list,
        p_w_list
    ):
        current_cost = np.mean(np.abs((source_points-target_points)))
        cost_all.append(current_cost)
        n_points = len(source_points)

        dL_de = J_L2proj(source_points, target_points)
        de_dpc = J_proj2pc(
            source_points,
            camera.camera_intrin_common_origin_.cx,
            camera.camera_intrin_common_origin_.cy,
            camera.camera_intrin_common_.width,
            camera.camera_intrin_cylinder_.hfov,
            camera.camera_intrin_cylinder_.cylinder_radius
            )
        dpc_dT=compute_delta_T_jacobian_from_matrix(
            T_b2c,
            T_w2b,
            delta_T,
            p_w
        )
    
        for i in range(n_points):
            # print(dL_de[i].shape)
            point_jacobian = de_dpc[i] @ (1*dpc_dT[i])  # (2,6)
            # print(point_jacobian.shape)
            H += point_jacobian.T @ point_jacobian
            b += point_jacobian.T @ dL_de[i].T
    print("Cost = ", np.mean(cost_all))
    print('H condition number',condition_number_eig(H))

    delta_xi = np.linalg.solve(H, -b)
    delta_update_T = SE3_exp(delta_xi[:, 0])
    new_T = delta_update_T @ delta_T

    return new_T


def update_GN_multiview_withtimediff(
    camera,
    source_points_list, 
    target_points_list,
    T_b2c_list, 
    T_w2b_list,
    p_w_list,
    T_w2b_params_list,
    delta_T_fake,
    delta_T = None,
    delta_t = 0):
    if delta_T is None:
        delta_T = np.eye(4)

    H = np.zeros((7, 7))
    b = np.zeros((7, 1))
    cost_all = []
    for source_points, target_points, T_b2c, T_w2b_withfakedeltaTt, p_w, (T1, T2, t1, t2, t_withfakedeltat) in zip(
        source_points_list, 
        target_points_list, 
        T_b2c_list, 
        T_w2b_list,
        p_w_list,
        T_w2b_params_list,
    ):
        current_cost = np.mean(np.abs((source_points-target_points)))
        cost_all.append(current_cost)
        n_points = len(source_points)
        T_b2w_withfakedeltat, _ = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat)
        _, db2w_dt = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat + delta_t)
        dw2b_dt = -db2w_dt

        dL_de = J_L2proj(source_points, target_points)
        de_dpc = J_proj2pc(
            source_points,
            camera.camera_intrin_common_origin_.cx,
            camera.camera_intrin_common_origin_.cy,
            camera.camera_intrin_common_.width,
            camera.camera_intrin_cylinder_.hfov,
            camera.camera_intrin_cylinder_.cylinder_radius
            )
        dpc_dT = compute_delta_T_jacobian_from_matrix(
            T_b2c,
            T_w2b_withfakedeltaTt,
            delta_T,
            p_w
        )
        dpc_dfinterp = compute_finterp_jacobian_from_matrix(
            T_b2c,
            delta_T,
            delta_T_fake,
            np.linalg.inv(T_b2w_withfakedeltat),
            p_w)
    
        for i in range(n_points):
            # print(dL_de[i].shape)
            point_jacobian_dT = de_dpc[i] @ (1*dpc_dT[i])  # (2,6)
            point_jacobian_dt = de_dpc[i] @ dpc_dfinterp[i] @ dw2b_dt # (2,1)
            point_jacobian = np.concatenate([point_jacobian_dT, point_jacobian_dt],axis=1)
            # print(point_jacobian.shape)
            H += point_jacobian.T @ point_jacobian
            b += point_jacobian.T @ dL_de[i].T
    print("Cost = ", np.mean(cost_all))
    print('H condition number',condition_number_eig(H))
    
    delta_xi = np.linalg.solve(H, -b)
    delta_update_T = SE3_exp(delta_xi[:6,:][:, 0])

    new_T = delta_update_T @ delta_T
    new_t = delta_xi[-1,-1] + delta_t


    return new_T, new_t


def update_GN_multiview_withtimediff_pinhole(
    camera,
    source_points_list, 
    target_points_list,
    T_b2c_list, 
    T_w2b_list,
    p_w_list,
    T_w2b_params_list,
    delta_T_fake,
    delta_T = None,
    delta_t = 0,
    logger = None
    ):
    if delta_T is None:
        delta_T = np.eye(4)

    H = np.zeros((7, 7))
    b = np.zeros((7, 1))
    cost_all = []
    for source_points, target_points, T_b2c, T_w2b_withfakedeltaTt, p_w, (T1, T2, t1, t2, t_withfakedeltat) in zip(
        source_points_list, 
        target_points_list, 
        T_b2c_list, 
        T_w2b_list,
        p_w_list,
        T_w2b_params_list,
    ):
        current_cost = np.mean(np.abs((source_points-target_points)))
        cost_all.append(current_cost)
        n_points = len(source_points)
        T_w2b_withfakedeltat, _ = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat)
        _, dw2b_dt = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat + delta_t)
        # dw2b_dt = -db2w_dt

        dL_de = J_L2proj(source_points, target_points)
        curr_T_w2c = T_b2c @ T_w2b_withfakedeltaTt
        de_dpc = J_proj2pc_pinhole(
            source_points,
            cx = camera.cx,
            cy = camera.cy,
            fx= camera.fx,
            fy = camera.fy,
            depths= ((curr_T_w2c[:3,:3] @ p_w.T + curr_T_w2c[:3,3:]).T)[:,2]
            )
        dpc_dT = compute_delta_T_jacobian_from_matrix(
            T_b2c,
            T_w2b_withfakedeltaTt,
            delta_T,
            p_w
        )
        dpc_dfinterp = compute_finterp_jacobian_from_matrix(
            T_b2c,
            delta_T,
            delta_T_fake,
            T_w2b_withfakedeltat,
            p_w)
    
        for i in range(n_points):
            # print(dL_de[i].shape)
            point_jacobian_dT = de_dpc[i] @ (1*dpc_dT[i])  # (2,6)
            point_jacobian_dt = de_dpc[i] @ dpc_dfinterp[i] @ dw2b_dt # (2,1)
            point_jacobian = np.concatenate([point_jacobian_dT, point_jacobian_dt],axis=1)
            # print(point_jacobian.shape)
            H += point_jacobian.T @ point_jacobian
            b += point_jacobian.T @ dL_de[i].T
    if logger is not None:
        logger.info(f"Cost = {np.mean(cost_all):.3f}")
        logger.info(f"H condition number: {condition_number_eig(H):.3f}")
    else:
        print(f"Cost = {np.mean(cost_all):.3f}")
        print(f"H condition number: {condition_number_eig(H):.3f}")
    
    delta_xi = np.linalg.solve(H, -b)
    delta_update_T = SE3_exp(delta_xi[:6,:][:, 0])

    new_T = delta_update_T @ delta_T
    new_t = delta_t - delta_xi[-1,-1]


    return new_T, new_t


def update_GN_multiview_T_pinhole(
    camera,
    source_points_list, 
    target_points_list,
    T_b2c_list, 
    T_w2b_list,
    p_w_list,
    T_w2b_params_list,
    delta_T_fake,
    delta_T = None,
    delta_t = 0,
    logger = None
    ):

    if delta_T is None:
        delta_T = np.eye(4)

    H = np.zeros((6, 6))
    b = np.zeros((6, 1))
    cost_all = []
    for source_points, target_points, T_b2c, T_w2b_withfakedeltaTt, p_w, (T1, T2, t1, t2, t_withfakedeltat) in zip(
        source_points_list, 
        target_points_list, 
        T_b2c_list, 
        T_w2b_list,
        p_w_list,
        T_w2b_params_list,
    ):
        current_cost = np.mean(np.abs((source_points-target_points)))
        cost_all.append(current_cost)
        n_points = len(source_points)
        # T_w2b_withfakedeltat, _ = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat)
        # _, dw2b_dt = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat + delta_t)
        # dw2b_dt = -db2w_dt

        dL_de = J_L2proj(source_points, target_points)
        curr_T_w2c = T_b2c @ T_w2b_withfakedeltaTt
        de_dpc = J_proj2pc_pinhole(
            source_points,
            cx = camera.cx,
            cy = camera.cy,
            fx= camera.fx,
            fy = camera.fy,
            depths= ((curr_T_w2c[:3,:3] @ p_w.T + curr_T_w2c[:3,3:]).T)[:,2]
            )
        dpc_dT = compute_delta_T_jacobian_from_matrix(
            T_b2c,
            T_w2b_withfakedeltaTt,
            delta_T,
            p_w
        )
        # dpc_dfinterp = compute_finterp_jacobian_from_matrix(
        #     T_b2c,
        #     delta_T,
        #     delta_T_fake,
        #     T_w2b_withfakedeltat,
        #     p_w)
    
        for i in range(n_points):
            # print(dL_de[i].shape)
            point_jacobian_dT = de_dpc[i] @ (1*dpc_dT[i])  # (2,6)
            H += point_jacobian_dT.T @ point_jacobian_dT
            b += point_jacobian_dT.T @ dL_de[i].T

    if logger is not None:
        logger.info(f"Cost = {np.mean(cost_all):.3f}")
        logger.info(f"H condition number: {condition_number_eig(H):.3f}")
    else:
        print(f"Cost = {np.mean(cost_all):.3f}")
        print(f"H condition number: {condition_number_eig(H):.3f}")
    
    delta_xi = np.linalg.solve(H, -b)
    delta_update_T = SE3_exp(delta_xi[:6,:][:, 0])

    new_T = delta_update_T @ delta_T
    # new_t = delta_t - delta_xi[-1,-1]


    return new_T, 0


def update_GN_multiview_t_pinhole(
    camera,
    source_points_list, 
    target_points_list,
    T_b2c_list, 
    T_w2b_list,
    p_w_list,
    T_w2b_params_list,
    delta_T_fake,
    delta_T = None,
    delta_t = 0):
    if delta_T is None:
        delta_T = np.eye(4)

    H = 0.0
    b = 0.0
    cost_all = []
    for source_points, target_points, T_b2c, T_w2b_withfakedeltaTt, p_w, (T1, T2, t1, t2, t_withfakedeltat) in zip(
        source_points_list, 
        target_points_list, 
        T_b2c_list, 
        T_w2b_list,
        p_w_list,
        T_w2b_params_list,
    ):
        current_cost = np.mean(np.abs((source_points-target_points)))
        cost_all.append(current_cost)
        n_points = len(source_points)
        T_w2b_withfakedeltat, _ = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat)
        _, dw2b_dt = pose_interpolation_with_gradient(T1, T2, t1, t2, t_withfakedeltat + delta_t)
        # dw2b_dt = -db2w_dt

        dL_de = J_L2proj(source_points, target_points)
        curr_T_w2c = T_b2c @ T_w2b_withfakedeltaTt
        de_dpc = J_proj2pc_pinhole(
            source_points,
            cx = camera.cx,
            cy = camera.cy,
            fx= camera.fx,
            fy = camera.fy,
            depths= ((curr_T_w2c[:3,:3] @ p_w.T + curr_T_w2c[:3,3:]).T)[:,2]
            )
        dpc_dT = compute_delta_T_jacobian_from_matrix(
            T_b2c,
            T_w2b_withfakedeltaTt,
            delta_T,
            p_w
        )
        dpc_dfinterp = compute_finterp_jacobian_from_matrix(
            T_b2c,
            delta_T,
            delta_T_fake,
            T_w2b_withfakedeltat,
            p_w)
    
        for i in range(n_points):
            # print(dL_de[i].shape)
            # point_jacobian_dT = de_dpc[i] @ (1*dpc_dT[i])  # (2,6)
            point_jacobian_dt = de_dpc[i] @ dpc_dfinterp[i] @ dw2b_dt # (2,1)
            # point_jacobian = np.concatenate([point_jacobian_dT, point_jacobian_dt],axis=1)
            # print(point_jacobian.shape)
            H += (point_jacobian_dt.T @ point_jacobian_dt).flatten()
            b += (point_jacobian_dt.T @ dL_de[i].T).flatten()
    print("Cost = ", np.mean(cost_all))
    # print('H condition number',condition_number_eig(H))
    
    if abs(H) < 1e-12:
        print("Warning: Hessian is nearly singular")
        delta_xi = 0.0
    else:
        delta_xi = - b / H
    new_t = delta_t - delta_xi

    return delta_T, new_t