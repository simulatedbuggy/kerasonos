import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


df = pd.read_csv("./keratoconus_dataset.csv")
x_axis = np.linspace(-6, 6, 400)
y_axis = np.linspace(-6, 6, 400)
X, Y = np.meshgrid(x_axis, y_axis)



patient = df.loc[199]
print(patient)

#for anterior (front) mesh
r_x_front = 337.5 / patient.K1_Front_Flat
r_y_front = 337.5 / patient.K2_Front_Steep

print(f"radius of curvature K1_Front_Flat: {r_x_front}")
print(f"radius of curvature K2_Front_Steep: {r_y_front}")

#for posterior (back) mesh
r_x_back = -40 / patient.K1_Back
r_y_back = -40 / patient.K2_Back

print(f"radius of curvature K1_Back: {r_x_back}")
print(f"radius of curvature K2_Back: {r_y_back}")

#central thickness of cornea
central_thickness = patient.Central_Thickness / 1000
#Biconic tranformation of the meshgrid (Anterior)
q_front = patient.Q_Value_Front
q_back = patient.Q_Value_Back
# numerator = (X**2/r_x_front) + (Y**2/r_y_front)
# root_term = 1 - (1 + q_front) * ((X**2 / r_x_front**2) + (Y**2 / r_y_front**2))
# root_term = np.maximum(root_term, 0)
# denominator = 1 + root_term

# Z_front = numerator/denominator
print("3D mesh Generated Successfully :>)")

def biconic_trans(X, Y, q, r_x, r_y):
    """for tranfoming meshgid into egg shaped based on parameters, q-spherificity, r_x radius of curvature x r_y radius of curvature y"""
    numerator = (X**2/r_x) +(Y**2/r_y)
    root_term = 1 - (1 + q) * ((X**2 / r_x**2) + (Y**2 / r_y**2))
    root_term = np.maximum(root_term, 0)
    denominator = 1 + np.sqrt(root_term)
    return numerator/denominator

Z_front = biconic_trans(X, Y, q_front, r_x_front, r_y_front)
#posterior_map = biconic_trans(q_back, r_x_back, r_y_back)

# #3D visulization of the mesh after transformation
# fig = plt.figure(figsize = (10, 8))
# ax = fig.add_subplot(111, projection='3d')

# surf = ax.plot_surface(X, Y, posterior_map, cmap='viridis', edgecolor='none', alpha=0.9)

# ax.set_title('Anterior Cornea Base Mesh (Biconic Ellipsoid)', fontsize=14)
# ax.set_xlabel('X axis (mm)')
# ax.set_ylabel('Y axis (mm)')
# ax.set_zlabel('Z Elevation (mm)')

# fig.colorbar(surf, shrink=0.5, aspect=5, label='Elevation (mm)')

# plt.show()

# changing coordinate system to polar for zernike polynomial tranformation
R = np.hypot(X, Y)
Theta = np.arctan2(Y, X)

max_radius = 3.0
rho = R / max_radius

mask = rho <= 1.0
rho = rho * mask
print("Intializing Zero Numpy Matrix...")

Z_bumps = np.zeros_like(Z_front)
#Z_bumps_back = np.zeros_like(posterior_map)

print("Moving to Zernike Tranformations to Zero numpy Matrix...")
print("coma...")
# 1. The Math Formulas (Notice one uses Cosine, one uses Sine)
def zernike_coma_horiz(rho, theta):
    return np.sqrt(8) * (3 * rho**3 - 2 * rho) * np.cos(theta) # The 0° formula

def zernike_coma_vert(rho, theta):
    return np.sqrt(8) * (3 * rho**3 - 2 * rho) * np.sin(theta) # The 90° formula

# 2. Pulling from your exact data
coma_ant_0 = patient.Coma_Ant_0 / 1000   # -3.227
coma_ant_90 = patient.Coma_Ant_90 / 1000#  0.381

# for posterior mesh
coma_post_0 = patient.Coma_Post_0 / 1000
coma_post_90 = patient.Coma_Post_90 / 1000

# 3. Adding them both to the bumps!
Z_bumps += coma_ant_0 * zernike_coma_horiz(rho, Theta)
Z_bumps += coma_ant_90 * zernike_coma_vert(rho, Theta)

# Z_bumps_back += coma_post_0 * zernike_coma_horiz(rho, Theta)
# Z_bumps_back += coma_post_90 * zernike_coma_vert(rho, Theta)

print("Trefoil...")
# 1. The Trefoil Math Formulas
def zernike_trefoil_0(rho, theta):
    return np.sqrt(8) * (rho**3) * np.cos(3 * theta) # The 0° (Cosine) knob

def zernike_trefoil_30(rho, theta):
    return np.sqrt(8) * (rho**3) * np.sin(3 * theta) # The 30° (Sine) knob

# 2. Pulling from your exact data
trefoil_0 = patient.Trefoil_0 / 1000  #  0.615
trefoil_30 = patient.Trefoil_30 / 1000 # -1.764

# 3. Adding them both to the bumps!
Z_bumps += trefoil_0 * zernike_trefoil_0(rho, Theta)
Z_bumps += trefoil_30 * zernike_trefoil_30(rho, Theta)

print("Tetrafoil...")
# 1. The Tetrafoil Math Formulas
def zernike_tetrafoil_0(rho, theta):
    return np.sqrt(10) * (rho**4) * np.cos(4 * theta) # The 0° (Cosine) knob

def zernike_tetrafoil_22_5(rho, theta):
    return np.sqrt(10) * (rho**4) * np.sin(4 * theta) # The 22.5° (Sine) knob

# 2. Pulling from your exact data
tetrafoil_0 = patient['Tetrafoil_0'] / 1000
tetrafoil_22_5 = patient['Tetrafoil_22.5'] / 1000

# 3. Adding them both to the master bumps array!
Z_bumps += tetrafoil_0 * zernike_tetrafoil_0(rho, Theta)
Z_bumps += tetrafoil_22_5 * zernike_tetrafoil_22_5(rho, Theta)

print("Transforamtion Done :>)")

Z_final = Z_front + Z_bumps
# Z_final_back = (-posterior_map + Z_bumps_back) - central_thickness


# #Visualizing corneal shape after zernike tranformation
# Z_plot = np.where(R <= max_radius, Z_final, np.nan)

# #Set up the 3D figure
# fig = plt.figure(figsize=(10, 8))
# ax = fig.add_subplot(111, projection='3d')

# # We'll use 'coolwarm' for the color map this time—it highlights peaks (red) and valleys (blue) beautifully.
# surf = ax.plot_surface(X, Y, Z_plot, cmap='coolwarm', edgecolor='none', alpha=0.9)

# ax.set_title('Patient 199: Complete Anterior Corneal Surface\n(Base + Coma + Trefoil + Tetrafoil)', fontsize=14)
# ax.set_xlabel('X axis (mm)')
# ax.set_ylabel('Y axis (mm)')
# ax.set_zlabel('Z Elevation (mm)')

# ax.set_box_aspect([1, 1, 0.5])

# fig.colorbar(surf, shrink=0.5, aspect=5, label='Elevation (mm)')

# plt.show()


# # 1. Mask both surfaces to cut off the square corners
# Z_plot_front = np.where(R <= max_radius, Z_final, np.nan)
# Z_plot_back = np.where(R <= max_radius, Z_final_back, np.nan)

# # 2. Set up the 3D figure
# fig = plt.figure(figsize=(12, 8)) # Made slightly wider to accommodate two colorbars
# ax = fig.add_subplot(111, projection='3d')

# # 3. Plot Anterior (Front) Mesh
# # Using 'Blues' and an alpha of 0.5 to make it semi-transparent (like glass)
# surf_front = ax.plot_surface(X, Y, Z_plot_front, cmap='Blues', edgecolor='none', alpha=0.5)

# # 4. Plot Posterior (Back) Mesh
# # Using 'Oranges' and an alpha of 0.9 to make it highly visible beneath the front layer
# surf_back = ax.plot_surface(X, Y, Z_plot_back, cmap='Oranges', edgecolor='none', alpha=0.9)

# # 5. Labels and Formatting
# ax.set_title('Patient 3078: Complete Corneal Volume\n(Anterior & Posterior Surfaces)', fontsize=14)
# ax.set_xlabel('X axis (mm)')
# ax.set_ylabel('Y axis (mm)')
# ax.set_zlabel('Z Elevation (mm)')

# # Lock the aspect ratio so the 3D space isn't artificially stretched
# # 1. Calculate the physical span of your axes
# x_range = X.max() - X.min()  # Should be 12.0
# y_range = Y.max() - Y.min()  # Should be 12.0

# # 2. Calculate the total Z-span from the highest front point to the lowest back point
# # We use np.nanmax and np.nanmin to ignore the masked corners
# z_max = np.nanmax(Z_plot_front)
# z_min = np.nanmin(Z_plot_back)
# z_range = z_max - z_min      # Should be roughly 3.5 to 4.0

# # 3. Lock the visual box to the physical data ratio
# ax.set_box_aspect((x_range, y_range, z_range))

# # 6. Add Colorbars (One for each surface so you can read the distinct elevations)
# fig.colorbar(surf_front, shrink=0.5, aspect=10, label='Anterior Elevation (mm)', pad=0.02)
# fig.colorbar(surf_back, shrink=0.5, aspect=10, label='Posterior Elevation (mm)', pad=0.08)

# plt.show()

# # Pachymetry Thickness plot
# # 1. Calculate Thickness (Anterior minus Posterior)
# # Both arrays should already have the np.nan mask applied to the corners
# thickness_mm = Z_plot_front - Z_plot_back

# # 2. Convert millimeters to micrometers (medical standard)
# thickness_microns = thickness_mm * 1000

# # 3. Set up the 2D figure
# fig, ax = plt.subplots(figsize=(8, 8))

# # 4. Plot the contour map using a reversed colormap
# # 'turbo_r' or 'jet_r' makes thin areas red/warm and thick areas blue/cool
# contour = ax.contourf(X, Y, thickness_microns, levels=50, cmap='turbo_r')

# # 5. Formatting
# ax.set_title('Patient 3078: Pachymetry (Thickness) Map\nVisualizing the Keratoconus Cone', fontsize=14)
# ax.set_xlabel('X axis (mm)')
# ax.set_ylabel('Y axis (mm)')

# # Crucial: Keep the circle perfectly round, preventing Matplotlib stretching
# ax.set_aspect('equal') 

# # Add the clinical legend
# fig.colorbar(contour, label='Corneal Thickness (microns)', shrink=0.8)

# plt.show()
# #Countour Plot
# fig, ax = plt.subplots(figsize=(8, 8))
# contour_filled = ax.contourf(X, Y, Z_plot, levels=20, cmap='turbo', alpha=0.9)

# ax.contour(X, Y, Z_plot, levels=20, colors='black', linewidths=0.5, alpha=0.5)

# ax.set_aspect('equal') # CRITICAL: Keeps the cornea perfectly round, not stretched
# ax.set_title('Pentacam-Style 2D Elevation Map\nPatient 199 (Keratoconus)', fontsize=14, fontweight='bold')
# ax.set_xlabel('Nasal / Temporal (mm)')
# ax.set_ylabel('Superior / Inferior (mm)')

# cbar = fig.colorbar(contour_filled, ax=ax, shrink=0.8)
# cbar.set_label('Elevation (mm)', rotation=270, labelpad=15)

# plt.grid(True, linestyle='--', alpha=0.3)

# plt.show()

#calculating surface normal vectors for anterior and posterior surface of cornea
def surface_normal(mesh_grid):
    grid_size = 400
    physical_span = 12.0 
    dy = physical_span / grid_size
    dx = physical_span / grid_size
    dZ_dY, dZ_dX = np.gradient(mesh_grid, dy, dx)
    Nx = dZ_dX
    Ny = dZ_dY
    Nz = -np.ones_like(mesh_grid)

    magnitude = np.sqrt(Nx**2 + Ny**2 + Nz**2)
    norm_X = Nx / magnitude
    norm_Y = Ny / magnitude
    norm_Z = Nz / magnitude


    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 1. Apply your circular mask to hide the corners
    mask = rho <= 1.0

    # 2. Set a stride (step) to skip points so the plot is readable
    step = 5

    # 3. Apply the mask AND the stride to all plotting variables
    # We use np.where to turn invalid corners into np.nan (invisible)
    X_plot = np.where(mask, X, np.nan)[::step, ::step]
    Y_plot = np.where(mask, Y, np.nan)[::step, ::step]
    Z_plot = np.where(mask, Z_final, np.nan)[::step, ::step]

    Nx_plot = np.where(mask, norm_X, np.nan)[::step, ::step]
    Ny_plot = np.where(mask, norm_Y, np.nan)[::step, ::step]
    Nz_plot = np.where(mask, norm_Z, np.nan)[::step, ::step]

    # 4. Plot the actual surface (made semi-transparent so arrows stand out)
    ax.plot_surface(X, Y, np.where(mask, Z_final, np.nan), cmap='turbo', alpha=0.5)

    # 5. Plot the normal vectors
    # length: visual size of the arrows. normalize=True keeps them uniform.
    ax.quiver(X_plot, Y_plot, Z_plot,
            Nx_plot, Ny_plot, Nz_plot,
            length=0.5, color='black', normalize=True, arrow_length_ratio=0.2)

    # 6. Force equal scaling so the shape isn't distorted
    ax.set_aspect('equal')
    ax.set_title("Corneal Surface Normals")
    plt.show()
    return norm_X, norm_Y, norm_Z

norm_X, norm_Y, norm_Z = surface_normal(Z_final)
print(norm_X, norm_Y, norm_Z)

# initializing bunch of rays
def initialize_rays(X, Y, start_z=-10.0, max_radius= 6.0):
    """
    Initializes a parallel bundle of rays directed at the cornea.
    """
    Z_origins = np.full_like(X, start_z)
    ray_origins = np.stack((X, Y, Z_origins), axis=-1)

    ray_directions = np.zeros_like(ray_origins)
    ray_directions[..., 2] = 1.0

    rho = np.sqrt(X**2 + Y**2)
    active_rays = rho <= max_radius

    return ray_origins, ray_directions, active_rays

ray_origins, ray_directions, active_rays = initialize_rays(X, Y)

def visualize_rays(X, Y, Z_anterior, ray_origins, ray_directions, active_rays, step=20):
    """
    Visualizes the 3D corneal surface and incident rays using vector fields.
    
    Assumes:
    - ray_origins is an array of shape (N, M, 3) representing [X, Y, Z] starts.
    - ray_directions is an array of shape (N, M, 3) representing [U, V, W] vectors.
    - active_rays is a boolean array of shape (N, M) where True = valid ray.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 1. Subsample the boolean mask first
    mask_sub = active_rays[::step, ::step]

    # 2. Extract and subsample the Ray Origins (X, Y, Z)
    # Applying [mask_sub] flattens the arrays to 1D, keeping only valid, subsampled rays
    Ox = ray_origins[::step, ::step, 0][mask_sub]
    Oy = ray_origins[::step, ::step, 1][mask_sub]
    Oz = ray_origins[::step, ::step, 2][mask_sub]

    # 3. Extract and subsample the Ray Directions (U, V, W)
    U = ray_directions[::step, ::step, 0][mask_sub]
    V = ray_directions[::step, ::step, 1][mask_sub]
    W = ray_directions[::step, ::step, 2][mask_sub]

    # 4. Plot the rays using quiver
    # normalize=True forces arrows to be visually consistent if your direction vectors vary
    ax.quiver(Ox, Oy, Oz, U, V, W, 
              length=5.0,           # Adjust this length to make arrows reach the mesh
              color='gold', 
              alpha=0.7, 
              arrow_length_ratio=0.1,
              normalize=True)

    # 5. Plot the Anterior Cornea for context
    # We plot the full resolution mesh here (no step) for maximum visual smoothness
    ax.plot_surface(X, Y, Z_anterior, cmap='turbo', alpha=0.6, edgecolor='none')

    # 6. Formatting the plot
    ax.set_title("3D Corneal Ray-Tracing: Incident Vectors")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    
    # Set limits to keep the aspect ratio relatively square
    ax.set_xlim([-6, 6])
    ax.set_ylim([-6, 6])
    ax.set_zlim([-12, 2])

    plt.show()

#visualize_rays(X, Y, Z_final, ray_origins, ray_directions, active_rays)

#Calcuating incident angle of rays by calculating dot product between rays and the surface normals
N_AIR = 1.0
N_CORNEA = 1.376
anterior_normals = np.stack([norm_X, norm_Y, norm_Z], axis=-1)
magnitudes = np.linalg.norm(anterior_normals, axis=-1, keepdims=True)
anterior_normals = anterior_normals / magnitudes

def refract_rays(incident_rays, normals, n1, n2, active_mask):
    """
    Calculates the new direction of 3D rays after refracting through a boundary.
    
    Parameters:
    incident_rays (ndarray): The incoming ray direction vectors (Grid_X, Grid_Y, 3).
    normals (ndarray): The surface normal vectors at the intersection points (Grid_X, Grid_Y, 3).
    n1 (float): Refractive index of the origin medium.
    n2 (float): Refractive index of the destination medium.
    active_mask (ndarray): Boolean mask of active rays (Grid_X, Grid_Y).
    
    Returns:
    transmitted_rays (ndarray): The new ray vectors after refraction.
    valid_rays (ndarray): Updated mask turning off rays that hit Total Internal Reflection.
    """
    # 1. Refractive Index Ratio
    eta = n1 / n2
    
    # 2. Angle of Incidence (Cosine via Dot Product)
    # np.sum along axis=-1 handles the dot product of the (X, Y, Z) components 
    c = -np.sum(normals * incident_rays, axis=-1)
    
    # 3. Total Internal Reflection (TIR) Check
    radicand = 1.0 - (eta**2) * (1.0 - c**2)
    
    # A ray is valid if it was already active AND does not undergo TIR
    valid_rays = active_mask & (radicand >= 0)
    
    # 4. Initialize Output Array
    transmitted_rays = np.zeros_like(incident_rays)
    
    # 5. Apply 3D Vector Snell's Law (Only to valid rays)
    eta_c = eta * c[valid_rays]
    sqrt_radicand = np.sqrt(radicand[valid_rays])
    
    # Vector addition: T = eta * I + (eta * c - sqrt(radicand)) * N
    # We use [:, None] to broadcast the 1D scalar math against the 3D vectors
    transmitted_rays[valid_rays] = (
        (eta * incident_rays[valid_rays]) + 
        ((eta_c - sqrt_radicand)[:, None] * normals[valid_rays])
    )
    
    return transmitted_rays, valid_rays

ray_directions, active_rays = refract_rays(
    incident_rays=ray_directions, 
    normals=anterior_normals, 
    n1=N_AIR, 
    n2=N_CORNEA, 
    active_mask=active_rays
)

def visualize_refracted_rays(X, Y, Z_anterior, transmitted_rays, active_mask, stride=15, ray_length=3.0):
    """
    Renders the 3D corneal surface and the refracted ray bundle.
    
    Parameters:
    stride (int): Downsamples the grid. A stride of 15 plots 1 out of every 225 rays.
    ray_length (float): How long the physical lines should be drawn in the simulation space.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. Plot the Anterior Surface (Downsampled for speed)
    ax.plot_surface(X[::stride, ::stride], 
                    Y[::stride, ::stride], 
                    Z_anterior[::stride, ::stride], 
                    color='cyan', alpha=0.3, edgecolor='none')
    
    # 2. Downsample the arrays
    X_sub = X[::stride, ::stride]
    Y_sub = Y[::stride, ::stride]
    Z_sub = Z_anterior[::stride, ::stride]
    T_sub = transmitted_rays[::stride, ::stride]
    mask_sub = active_mask[::stride, ::stride]
    
    # 3. Extract only the ACTIVE rays (ignoring dead corners and TIR)
    x_start = X_sub[mask_sub]
    y_start = Y_sub[mask_sub]
    z_start = Z_sub[mask_sub]
    
    # Extract the X, Y, Z vector components of the transmitted rays
    dx = T_sub[mask_sub][:, 0]
    dy = T_sub[mask_sub][:, 1]
    dz = T_sub[mask_sub][:, 2]
    
    # 4. Plot the Rays using Quiver
    # normalize=True forces all drawn vectors to have the exact length specified by 'length'
    ax.quiver(x_start, y_start, z_start, 
              dx, dy, dz, 
              length=ray_length, color='gold', normalize=True, arrow_length_ratio=0.1, linewidth=1.5)
    
    # Formatting
    ax.set_title("3D Vector Ray-Tracing: Anterior Refraction", fontsize=14, pad=20)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    
    # Ensure the aspect ratio is strictly equal so angles don't look warped visually
    ax.set_box_aspect((1, 1, 1))
    
    plt.show()

visualize_refracted_rays(X, Y, Z_final, ray_directions, active_rays, stride=15, ray_length=3.0)
import numpy as np

def create_posterior_function(patient, max_radius=6.0):
    
    r_x_back = -40.0 / patient['K1_Back']
    r_y_back = -40.0 / patient['K2_Back']
    q_back = patient['Q_Value_Back']
    cct_mm = patient['Central_Thickness'] / 1000.0 
    
    coma_post_0 = patient['Coma_Post_0'] / 1000.0 if pd.notna(patient['Coma_Post_0']) else 0.0
    coma_post_90 = patient['Coma_Post_90'] / 1000.0 if pd.notna(patient['Coma_Post_90']) else 0.0

    def get_posterior_z(X, Y):
        # 1. Base Shape (Now passing X and Y dynamically!)
        Z_base = biconic_trans(X, Y, q_back, r_x_back, r_y_back)
        
        # 2. Zernike Bumps
        r2 = X**2 + Y**2
        rho = np.sqrt(r2) / max_radius
        theta = np.arctan2(Y, X)
        valid_mask = rho <= 1.0
        
        Z_bumps_mm = np.zeros_like(X)
        if coma_post_0 != 0.0:
            Z_bumps_mm = np.where(valid_mask, Z_bumps_mm + coma_post_0 * zernike_coma_horiz(rho, theta), Z_bumps_mm)
        if coma_post_90 != 0.0:
            Z_bumps_mm = np.where(valid_mask, Z_bumps_mm + coma_post_90 * zernike_coma_vert(rho, theta), Z_bumps_mm)
        
        # 3. Final offset
        return (Z_base + Z_bumps_mm) - cct_mm

    return get_posterior_z

posterior_map = create_posterior_function(patient)


Dx = ray_directions[active_rays, 0]
Dy = ray_directions[active_rays, 1]
Dz = ray_directions[active_rays, 2]

# 2. EXTRACT ORIGIN VECTORS (The missing link!)
# We take your front surface grids and apply the exact same active_rays mask.
# This flattens them into 1D arrays of just the valid starting points.
Ox = X[active_rays]
Oy = Y[active_rays]
Oz = Z_final[active_rays]

def find_posterior_intersection(Ox, Oy, Oz, Dx, Dy, Dz, get_posterior_z, tolerance=1e-6, max_iters=15):
    """
    Vectorized fixed-point iteration to find the exact 3D intersection 
    of light rays with the posterior corneal surface.
    
    Parameters:
    Ox, Oy, Oz      : 1D arrays of the anterior intersection points (ray origins).
    Dx, Dy, Dz      : 1D arrays of the normalized refracted direction vectors.
    get_posterior_z : The custom closure function we built for the patient.
    tolerance       : Convergence threshold (1e-6 mm = 1 nanometer precision).
    max_iters       : Maximum loop iterations before forced exit.
    
    Returns:
    Hit_X, Hit_Y, Hit_Z : The exact 3D coordinates on the posterior mesh.
    """
    
    # 1. Initial guess for distance 't'
    # We estimate the posterior Z-height directly below the ray's anterior origin
    Z_initial_estimate = get_posterior_z(Ox, Oy)
    t = (Z_initial_estimate - Oz) / Dz
    
    for i in range(max_iters):
        # Project rays forward by distance 't'
        X_curr = Ox + t * Dx
        Y_curr = Oy + t * Dy
        
        # Query the exact posterior mesh height at these drifted coordinates
        Z_mesh = get_posterior_z(X_curr, Y_curr)
        
        # Calculate the updated distance 't' required to hit that Z_mesh height
        t_new = (Z_mesh - Oz) / Dz
        
        # Check for convergence (the largest error among all rays)
        error = np.max(np.abs(t_new - t))
        
        # If the largest error is smaller than our tolerance, all rays have converged
        if error < tolerance:
            print(f"Intersection converged in {i+1} iterations! Max error: {error:.2e} mm")
            t = t_new
            break
            
        t = t_new
        
    # Calculate final exact intersection 3D coordinates
    Hit_X = Ox + t * Dx
    Hit_Y = Oy + t * Dy
    Hit_Z = Oz + t * Dz
    
    return Hit_X, Hit_Y, Hit_Z

# 3. FIRE THE SOLVER
post_Hit_X, post_Hit_Y, post_Hit_Z = find_posterior_intersection(
    Ox, Oy, Oz, 
    Dx, Dy, Dz, 
    posterior_map
)

def calculate_posterior_normals(X_hits, Y_hits, get_posterior_z, delta=1e-5):
    """
    Calculates 3D normal vectors for an arbitrary, scattered array of ray 
    intersection points using central finite differences.
    """
    # Probe the surface height slightly to the left, right, top, and bottom
    Z_x_plus  = get_posterior_z(X_hits + delta, Y_hits)
    Z_x_minus = get_posterior_z(X_hits - delta, Y_hits)
    Z_y_plus  = get_posterior_z(X_hits, Y_hits + delta)
    Z_y_minus = get_posterior_z(X_hits, Y_hits - delta)
    
    # Calculate slopes (dZ/dX and dZ/dY)
    dZ_dX = (Z_x_plus - Z_x_minus) / (2 * delta)
    dZ_dY = (Z_y_plus - Z_y_minus) / (2 * delta)
    
    # Apply standard ray-tracing sign convention
    Nx = dZ_dX
    Ny = dZ_dY
    Nz = -np.ones_like(X_hits)
    
    # Normalize the vectors to unit length (length = 1)
    magnitude = np.sqrt(Nx**2 + Ny**2 + Nz**2)
    
    return Nx / magnitude, Ny / magnitude, Nz / magnitude

# 1. Calculate the 1D Normal components at the crash sites
post_Nx, post_Ny, post_Nz = calculate_posterior_normals(post_Hit_X, post_Hit_Y, posterior_map)

# 2. Stack them into an (N, 3) array so your refraction function can read them
posterior_normals = np.stack([post_Nx, post_Ny, post_Nz], axis=-1)

# 3. Stack your incident directions (Dx, Dy, Dz) back into an (N, 3) array
# (The light hasn't changed direction since entering the stroma, so we use the same D vectors)
incident_rays_post = np.stack([Dx, Dy, Dz], axis=-1)

# 4. Create a fresh boolean mask (Every ray that made it this far is currently valid)
active_mask_post = np.ones(len(Dx), dtype=bool)

# 5. Define the exact refractive indices for the back of the cornea
N_CORNEA = 1.376
N_AQUEOUS = 1.336

# 6. FIRE THE FINAL REFRACTION!
final_ray_directions, final_valid_rays = refract_rays(
    incident_rays=incident_rays_post, 
    normals=posterior_normals, 
    n1=N_CORNEA, 
    n2=N_AQUEOUS, 
    active_mask=active_mask_post
)

def plot_final_rays(post_X, post_Y, post_Z, final_D, valid_mask, stride=20, ray_length=10.0):
    """
    Creates a 3D visualization of the light rays exiting the posterior cornea.
    """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 1. Filter out the dead rays from the start
    # final_D is your (N, 3) array of final_ray_directions
    valid_X = post_X[valid_mask]
    valid_Y = post_Y[valid_mask]
    valid_Z = post_Z[valid_mask]
    
    valid_Dx = final_D[valid_mask, 0]
    valid_Dy = final_D[valid_mask, 1]
    valid_Dz = final_D[valid_mask, 2]
    
    # 2. Apply a stride to prevent Matplotlib from crashing
    plot_X = valid_X[::stride]
    plot_Y = valid_Y[::stride]
    plot_Z = valid_Z[::stride]
    
    plot_Dx = valid_Dx[::stride]
    plot_Dy = valid_Dy[::stride]
    plot_Dz = valid_Dz[::stride]
    
    # 3. Calculate the end points of the laser beams
    # Ray_End = Origin + distance * Direction
    end_X = plot_X + (ray_length * plot_Dx)
    end_Y = plot_Y + (ray_length * plot_Dy)
    end_Z = plot_Z + (ray_length * plot_Dz)
    
    # 4. Plot the rays one by one
    print(f"Plotting {len(plot_X)} rays (Stride: {stride})...")
    for i in range(len(plot_X)):
        ax.plot([plot_X[i], end_X[i]], 
                [plot_Y[i], end_Y[i]], 
                [plot_Z[i], end_Z[i]], 
                color='red', alpha=0.3, linewidth=0.5)
        
    # 5. Plot the scatter points where they exit the cornea
    ax.scatter(plot_X, plot_Y, plot_Z, color='black', s=1)
    
    # 6. Formatting
    ax.set_aspect('equal')
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Depth Z (mm)')
    ax.set_title('Rays Exiting Posterior Cornea')
    
    # Invert the Z-axis so light travels "down" into the screen naturally
    ax.invert_zaxis()
    
    plt.show()

#CKPT : plotting final distorted rays after anterior and posterior surfaces of cornea
# plot_final_rays(post_Hit_X, post_Hit_Y, post_Hit_Z, final_ray_directions, final_valid_rays)

def apply_pupil_mask(X_post, Y_post, Z_post, D_vectors, active_mask, pupil_radius=2.0, iris_z_depth=3.6):
    """
    Cleans raw posterior data, projects rays to the iris plane, and blocks peripheral rays.
    
    Returns:
    surviving_origins    : (N, 3) matrix of ray positions exactly at the iris plane.
    surviving_directions : (N, 3) matrix of ray directions.
    """
    # 1. Clean the data: Extract only the rays that survived the cornea
    alive_X = X_post[active_mask]
    alive_Y = Y_post[active_mask]
    alive_Z = Z_post[active_mask]
    
    alive_Dx = D_vectors[active_mask, 0]
    alive_Dy = D_vectors[active_mask, 1]
    alive_Dz = D_vectors[active_mask, 2]

    # 2. Project forward to the Iris Plane
    t = (iris_z_depth - alive_Z) / alive_Dz
    X_iris = alive_X + t * alive_Dx
    Y_iris = alive_Y + t * alive_Dy

    # 3. The Bouncer Check (X^2 + Y^2 <= R^2)
    passed = (X_iris**2 + Y_iris**2) <= (pupil_radius**2)

    # 4. Package the surviving rays into perfectly clean (N, 3) matrices
    # Notice we set the Z-origin for all surviving rays to exactly iris_z_depth
    surviving_origins = np.stack([
        X_iris[passed], 
        Y_iris[passed], 
        np.full(np.sum(passed), iris_z_depth)
    ], axis=-1)
    
    surviving_directions = np.stack([
        alive_Dx[passed], 
        alive_Dy[passed], 
        alive_Dz[passed]
    ], axis=-1)

    print(f"Pupil Bouncer: {np.sum(passed)} / {len(passed)} rays cleared the {pupil_radius*2}mm aperture.")
    
    return surviving_origins, surviving_directions

iris_origins, iris_directions = apply_pupil_mask(
    X_post = post_Hit_X,            
    Y_post = post_Hit_Y,            
    Z_post = post_Hit_Z,            
    D_vectors = final_ray_directions, 
    active_mask = final_valid_rays,  
    pupil_radius = 2.0
)


def apply_thin_lens(origins, directions, lens_z_depth=+7.0, lens_power_diopters=21.0, n_vitreous=1.336):
    """
    Projects rays to the lens plane and bends them toward the visual axis.
    Fully robust to both positive and negative Z coordinate systems.
    """
    # 1. Project to the Lens plane
    t = (lens_z_depth - origins[:, 2]) / directions[:, 2]
    
    X_lens = origins[:, 0] + t * directions[:, 0]
    Y_lens = origins[:, 1] + t * directions[:, 1]
    
    # 2. Calculate focal length in mm
    f_mm = (n_vitreous / lens_power_diopters) * 1000.0
    
    # 3. Apply the Z-Agnostic Paraxial Bend
    # We calculate the precise inward angular push needed to cross the center at f_mm
    bend_x = -X_lens / f_mm
    bend_y = -Y_lens / f_mm
    
    new_Dx = directions[:, 0] + bend_x * np.abs(directions[:, 2])
    new_Dy = directions[:, 1] + bend_y * np.abs(directions[:, 2])
    new_Dz = directions[:, 2] # Preserve the exact Z-direction (forward)
    
    # 4. Normalize back into unit vectors
    magnitude = np.sqrt(new_Dx**2 + new_Dy**2 + new_Dz**2)
    
    new_Dx /= magnitude
    new_Dy /= magnitude
    new_Dz /= magnitude
    
    # 5. Package into clean (N, 3) matrices
    lens_origins = np.stack([X_lens, Y_lens, np.full_like(X_lens, lens_z_depth)], axis=-1)
    lens_directions = np.stack([new_Dx, new_Dy, new_Dz], axis=-1)
    
    return lens_origins, lens_directions

lens_origins, lens_directions = apply_thin_lens(
    iris_origins, 
    iris_directions, 
    lens_power_diopters=21.0
)

def project_to_retina(origins, directions, retina_z_depth=24.0):
    """Projects final rays to the retinal plane and returns 2D scatter coordinates."""
    t = (retina_z_depth - origins[:, 2]) / directions[:, 2]
    
    X_retina = origins[:, 0] + t * directions[:, 0]
    Y_retina = origins[:, 1] + t * directions[:, 1]
    
    return X_retina, Y_retina

X_retina, Y_retina = project_to_retina(
    lens_origins, 
    lens_directions, 
    retina_z_depth=24.0
)

def plot_retinal_psf(X_ret, Y_ret):
    """
    Plots the Point Spread Function on the Retinal Plane and calculates 
    the RMS spot radius in microns.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Calculate the RMS Spot Radius (converting mm to microns)
    # RMS = sqrt(mean(X^2 + Y^2))
    rms_radius = np.sqrt(np.mean(X_ret**2 + Y_ret**2)) * 1000.0
    
    # Plot the ray hits as tiny, semi-transparent dots to show light density
    # We use a low alpha so overlapping rays create "hotspots" of intensity
    ax.scatter(X_ret, Y_ret, s=2, color='green', alpha=0.1)
    
    # Formatting the window
    ax.set_aspect('equal')
    
    # Set a strict viewing window (0.4mm x 0.4mm) representing the fovea
    window_size = 1.0
    ax.set_xlim(-window_size, window_size)
    ax.set_ylim(-window_size, window_size)
    
    ax.set_title(f"Retinal Point Spread Function\nRMS Blur Radius: {rms_radius:.2f} µm")
    ax.set_xlabel("Retina X (mm)")
    ax.set_ylabel("Retina Y (mm)")
    
    # Draw crosshairs for the absolute geometric center (0,0)
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.axvline(0, color='black', linewidth=0.5, linestyle='--')
    
    plt.show()

plot_retinal_psf(X_retina, Y_retina)