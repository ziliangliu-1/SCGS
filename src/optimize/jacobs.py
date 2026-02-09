import numpy as np

from src.optimize.mse3 import skew_sym_mat


def compute_finterp_jacobian_from_matrix( T_b2c, delta_T, delta_T_fake, T_w2b, p_w_batch):
    n_points = p_w_batch.shape[0]
    
    R_delta = T_w2b[:3, :3]
    t_delta = T_w2b[:3, 3]
    
    
    p_delta = (R_delta @ p_w_batch.T).T + t_delta.reshape(1, 3)  # nx3
    
    J_batch = []
    
    for i in range(n_points):
        p_transformed = p_delta[i]
        
        # [∂p/∂rho, ∂p/∂phi]
        J_single = np.zeros((3, 6))
        
        # ∂p/∂rho = I
        J_single[:, :3] = np.eye(3)
        
        # ∂p/∂phi = -[p_transformed]×
        J_single[:, 3:] = -skew_sym_mat(p_transformed)
        
        J_single = (T_b2c @ delta_T @ delta_T_fake)[:3, :3] @ J_single

        J_batch.append(J_single)
    
    return J_batch


def compute_delta_T_jacobian_from_matrix( T_b2c, T_w2b, delta_T, p_w_batch):
    n_points = p_w_batch.shape[0]
    
    R_delta = delta_T[:3, :3]
    t_delta = delta_T[:3, 3]
    
    p_w_homo = np.hstack([p_w_batch, np.ones((n_points, 1))])
    p_b_homo = (T_w2b @ p_w_homo.T).T
    p_b = p_b_homo[:, :3]
    
    p_delta = (R_delta @ p_b.T).T + t_delta.reshape(1, 3)  # nx3
    
    J_batch = []
    
    for i in range(n_points):
        p_transformed = p_delta[i]
        
        J_single = np.zeros((3, 6))
        
        J_single[:, :3] = np.eye(3)
        
        J_single[:, 3:] = -skew_sym_mat(p_transformed)
        
        J_single = T_b2c[:3, :3] @ J_single

        J_batch.append(J_single)
    
    return J_batch

def J_proj2pc(uv,cx,cy,im_w,hfov,cylinder_radius)->list:
    dproj_uv_list=[]
    for (uraw, vraw) in uv:
            u = ((uraw - cx) / im_w) * hfov
            v = (vraw - cy) / cylinder_radius
            dproj_uv = np.array([
                [(im_w/hfov) * 1 / (1 + np.tan(u)*np.tan(u)), 0, -(im_w/hfov) * np.tan(u) / (1 + np.tan(u)*np.tan(u))],
                [-1*cylinder_radius * v * np.tan(u) / (1 + np.tan(u)*np.tan(u)), cylinder_radius / np.sqrt(1 + np.tan(u)*np.tan(u)), -cylinder_radius * v / (1 + np.tan(u) * np.tan(u))],
            ])
            # dproj_uv_dict[(uraw, vraw)] = dproj_uv
            dproj_uv_list.append(dproj_uv)
    
    return dproj_uv_list

def J_proj2pc_pinhole(uv,cx,cy,fx,fy,depths)->list:
    """
    Returns:
        ∂[u,v]/∂[X,Y,Z]
    """
    dproj_uv_list = []
    
    for i, (u_raw, v_raw) in enumerate(uv):
        Z = depths[i]
        
        X = (u_raw - cx) * Z / fx
        Y = (v_raw - cy) * Z / fy
        
        dproj_uv = np.array([
            [fx/Z,  0,     -fx*X/(Z*Z)],  # ∂u/∂[X,Y,Z]
            [0,     fy/Z,  -fy*Y/(Z*Z)]   # ∂v/∂[X,Y,Z]
        ])
        
        dproj_uv_list.append(dproj_uv)
    
    return dproj_uv_list

def J_L2proj(source_points, target_points):
    """
    L = (1/2) * Σ ||e_i||² = (1/2) * Σ (e_i^T * e_i)
    ∂L/∂e_i = e_i
    """
    # dL_de = error_vectors.flatten().reshape(1, -1)
    dL_de=[]
    for source,target in zip(source_points,target_points):
        dL_de.append(np.expand_dims(source-target,axis=0))
    
    return dL_de