# Linear Algebra Coding Projects (MML Chapter 2)

Six projects that group the exercises in [../README.md](../README.md) into
larger builds. Each one ends in something you can run and check against
NumPy or SciPy.

Write the core code yourself in plain Python or NumPy. Use `np.linalg` and
`scipy.linalg` only to check your answers.

Projects 3, 4 and 6 import the library from Project 1, so build Project 1
first.

## Project 1: Row-reduction library (MML 2.1–2.3)

A module, `rowreduce.py`, that the later projects import.

- The three elementary row operations: swap two rows, scale a row, and add a
  multiple of one row to another.
- `ref(A)`: Gaussian elimination to row echelon form, with partial pivoting.
- `rref(A)`: reduced row echelon form.
- `pivot_columns(A)` and `free_variables(A)`.
- `solve(A, b)`: returns one of three outcomes:
  - a unique solution,
  - no solution, or
  - a particular solution `x_p` plus a basis of the null space, so that every
    solution is `x_p + Σ λᵢ vᵢ`. Read the null space off the RREF with the
    Minus-1 trick.
- `inverse(A)`: reduce `[A | I]` to `[I | A⁻¹]` (Gauss–Jordan).

**Check:** compare your results with `np.linalg.solve`, `np.linalg.inv` and
`scipy.linalg.null_space` on 100 random matrices. Include some singular
matrices on purpose.

## Project 2: 2D system visualiser (MML 2.1)

Input: a 2×2 linear system. Output: a plot of both equations as lines,
labelled with which case applies:

- one solution (the lines cross),
- no solution (the lines are parallel), or
- infinitely many solutions (the lines are the same).

Decide the case with your own `rank()`, not from the plot.

**Extension:** a 3D version that draws three planes.

## Project 3: Vector-space and subspace tester (MML 2.4–2.6)

- `is_linearly_independent(vectors)`: stack the vectors as columns and check
  that every column is a pivot column.
- `basis_from_span(vectors)`: keep the pivot columns.
- `rank(A)`: also check that row rank equals column rank, using
  `rank(A) == rank(A.T)`.
- `is_subspace(membership_fn, dim)`: test random samples for the zero vector,
  closure under `+`, and closure under scalar multiplication. Try it on sets
  that are subspaces, such as a plane through the origin, and on sets that
  are not, such as a shifted plane or the unit circle.
- `coordinates(v, basis)`: find the coefficients that write `v` as a linear
  combination of the basis vectors.

## Project 4: Linear-map toolkit and change of basis (MML 2.7)

- `matrix_from_images(images_of_basis)`: build the transformation matrix of a
  linear map from where it sends the basis vectors.
- `change_basis(A, S, T)`: compute `Ã = T⁻¹AS`, then check on random vectors
  that `A` and `Ã` describe the same map.
- `kernel(A)` and `image(A)`, each returned as a basis.
- Assert the rank–nullity theorem: `dim ker + dim Im = n`.

## Project 5: Linear transformation gallery (MML 2.7–2.8)

An interactive matplotlib tool. It applies a matrix to a grid, the unit
square and a shape such as the letter "F". For each matrix it shows where the
basis vectors go and prints the determinant, the rank and the kernel.

Presets:

- rotation
- shear
- scaling
- reflection
- projection (rank 1: the whole plane collapses onto a line)
- an affine map `φ(x) = Ax + t`

**Extension:** add homogeneous coordinates, so that a chain of affine maps
becomes a single 3×3 matrix product.

## Project 6: Least squares as linear regression (MML 2.3, preview of Chapter 9)

1. Generate noisy data, for example `y = 3x + 2 + ε`.
2. Build the design matrix and solve the normal equations `AᵀA x = Aᵀb` with
   your own `solve()`, without `np.linalg`.
3. Fit polynomials of degree 1, 3 and 9 and plot them. The degree-9 fit shows
   overfitting.
4. Compare your answer with `np.linalg.lstsq`.
5. Use nearly collinear features and watch `AᵀA` become ill-conditioned. This
   is why Chapters 3 and 4 solve least squares with QR and SVD instead.

## Suggested order

1 → 3 → 4 → 6. Projects 2 and 5 are visual side projects: do them whenever
you want a break.
