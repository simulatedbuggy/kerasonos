# Kerasonos

**3D Corneal Topography Reconstruction & Vector Ray-Tracing Simulator for Keratoconus**

> [!NOTE]
> **Status & Provenance:** This repository contains **fragments of the owner's individual experimentation and ideation** from an early exploratory phase (`May–Jul 2026`). All simulation code (`main.py`) was written individually for learning, physics prototyping, and ideation — not as a finished or clinically validated tool.  
> **Documentation Note:** This `README.md` was generated with an LLM based on the existing source code and saved simulation outputs. The project is currently **on the back burner**, with plans to revisit and revive it soon.

Kerasonos models how irregular corneal geometry in **keratoconus** distorts incoming light across the human eye — propagating parallel ray bundles from air through the anterior cornea, stroma, posterior cornea, pupil aperture, and crystalline lens onto the retinal plane to quantify visual blur via the **Point Spread Function (PSF)** and **RMS spot radius (in µm)**.

---

## Vision & Motivation

Standard keratometry reduces the cornea to two orthogonal curvatures (`K1`, `K2`), which fails to capture the asymmetric conical bulging and higher-order aberrations (HOAs) that drive real-world ghosting, glare, and starbursts in keratoconus patients.

**Kerasonos** bridges clinical Pentacam/topography parameters and geometric optics from first principles:
- **Patient-driven geometry:** Parameterizes each eye directly from clinical metrics (`K1`, `K2`, `Q-value`, pachymetry, and Zernike aberration coefficients) in `keratoconus_dataset.csv`.
- **Full 3D vector physics:** Avoids paraxial shortcuts at the cornea by computing exact 3D surface normals and vector Snell's Law refraction at both anterior and posterior boundaries.
- **Quantitative visual quality:** Projects surviving rays to the foveal plane to measure how corneal distortion translates directly into retinal blur.

---

## Optical Simulation Pipeline

`main.py` executes a 6-stage vectorized pipeline in NumPy over a `400 × 400` (`[-6, +6] mm`) spatial mesh:

1. **Biconic Base Cornea (`biconic_trans`)**
   Builds anterior and posterior base meshes from flat/steep keratometry radii (`r = 337.5 / K` anterior, `-40 / K` posterior) and corneal asphericity (`Q_Value_Front`, `Q_Value_Back`).
2. **Zernike Higher-Order Aberrations (HOAs)**
   Applies polar coordinate transformations `(rho, theta)` and adds clinical Zernike modes:
   - **Anterior surface:** Horizontal/vertical **Coma** (`Z_3^±1`), **Trefoil** (`Z_3^±3`), and **Tetrafoil** (`Z_4^±4`).
   - **Posterior surface (`create_posterior_function`):** Posterior **Coma** offset by `Central_Thickness`.
3. **Anterior Normals & Air → Cornea Refraction (`surface_normal`, `refract_rays`)**
   Computes gradients (`np.gradient`) across the mesh and solves 3D vector Snell's Law (`n_air = 1.0 → n_cornea = 1.376`) with Total Internal Reflection (TIR) masking.
4. **Vectorized Posterior Intersection & Exit Refraction (`find_posterior_intersection`, `calculate_posterior_normals`)**
   Uses fixed-point iteration (`tolerance = 1e-6 mm`, 1 nm precision) to solve exact ray-surface intersections against the closed posterior function, computes finite-difference normals, and refracts into the aqueous humor (`n_cornea = 1.376 → n_aqueous = 1.336`).
5. **Pupil Aperture & Thin-Lens Propagation (`apply_pupil_mask`, `apply_thin_lens`)**
   Propagates rays to the iris plane (`z = 3.6 mm`, `2.0 mm` pupil radius), then applies paraxial crystalline lens bending (`21.0 D` at `z = +7.0 mm`, `n_vitreous = 1.336`).
6. **Retinal Projection & PSF Quantification (`project_to_retina`, `plot_retinal_psf`)**
   Projects rays onto the retinal plane (`z = 24.0 mm`), renders the 2D Point Spread Function scatter density, and calculates the **RMS blur radius** in microns (`µm`).

---

## Visual Walkthrough (Generated Simulation Outputs)

| Corneal Elevation & Volume | Pachymetry (Thickness) Map |
|---|---|
| ![Corneal Volume](assets/04_anterior_posterior_volume.png) | ![Pachymetry Map](assets/05_pachymetry_thickness_map.png) |

| 3D Anterior Refraction | Rays Exiting Posterior Cornea |
|---|---|
| ![Anterior Refraction](assets/09_anterior_refraction_refined.png) | ![Posterior Exit Rays](assets/10_posterior_exit_rays.png) |

| Retinal PSF (`1.0 mm` Window) | Retinal PSF (`3.0 mm` Aperture Run) |
|---|---|
| ![Retinal PSF 1mm](assets/12_retinal_psf_1mm.png) | ![Retinal PSF 3mm](assets/13_retinal_psf_3mm.png) |

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

By default, `main.py` loads `df.loc[199]` from `keratoconus_dataset.csv`, plots the corneal surface normals, anterior refraction vectors, and final retinal Point Spread Function (`plot_retinal_psf`), and prints convergence diagnostics and pupil ray survival counts.

---

## Repository Structure

```text
kerasonos/
├── main.py                    # End-to-end corneal mesh + 3D vector ray-tracer + PSF plotter
├── keratoconus_dataset.csv    # Clinical keratometry, pachymetry & Zernike HOA dataset
├── requirements.txt           # numpy, pandas, matplotlib
└── assets/                    # Rendered topography, ray-tracing & retinal PSF plots
```

---

## Notes & Future Direction

* **Current scope & status:** Early individual experimentation and ideation (`main.py` preserves exploratory checkpoints and commented intermediate plot calls). Currently parked on the back burner, with plans to revive and expand it in the future.
* **Planned revival ideas:** Extract CLI arguments for arbitrary patient index selection, add wavefront OPD / Strehl ratio metrics, and support batch comparison across healthy vs. keratoconic cohorts.
