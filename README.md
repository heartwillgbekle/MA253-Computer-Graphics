# Computer Graphics: Using Matrix Transformations and Orthogonal Projections to Display 3D Objects on 2D Screens

Supplementary computational materials for Heartwill Gbekle's MA 253 individual bonus project, Colby College, December 2026.

## Contents
- `computer_graphics.py`: complete matrix-based implementation and numerical verification.
- `requirements.txt`: Python dependencies.
- `results.txt`: output from the verification run.
- `figures/transformation_stages.png`: four successive orthographic screen views.
- `figures/rotation_order.png`: comparison of the two rotation orders.

## Run
Python 3 is required. Open a terminal in this folder and run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 computer_graphics.py
```

The script prints the computed matrices and verification results and regenerates both figures in `figures/`. It uses NumPy for matrix multiplication and Matplotlib for plotting the calculated 2D coordinates, not for the geometric transformations themselves.

## Mathematical model
The unit cube has eight vertices and twelve edges. The script applies scaling by (2, 1, 1.5), rotation about x by 30 degrees, rotation about y by 45 degrees, and orthogonal projection onto the xy-plane. The combined matrix is M = D Ry Rx S. Assertions verify the combined matrix, agreement with successive transformations, the kernel vector, orthogonality of both rotations, and rank 2. The reported nullity is 1.

## Sources
- H. Anton and C. Rorres, *Elementary Linear Algebra: Applications Version*, section 10.9, “Computer Graphics,” pp. 595–600, 602.
- O. Bretscher, *Linear Algebra with Applications*, section 2.2, “Linear Transformations in Geometry,” p. 65.

The cube, chosen transformation parameters and calculations adapt the textbook methodology. The implementation was developed with ChatGPT assistance; the mathematical report should explain and verify the results independently. Edition and publication-year details should be confirmed against the course textbooks. Textbook excerpts are not redistributed in this package.
