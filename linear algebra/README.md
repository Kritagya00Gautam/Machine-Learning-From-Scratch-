# Linear Algebra: What to Code (MML Chapter 2)

Coding exercises for Chapter 2 of *Mathematics for Machine Learning*
([../referneces/mml-book.pdf](../referneces/mml-book.pdf)).

Write each one from scratch in plain Python or NumPy, without `np.linalg`
doing the work. Then check your result against NumPy or SciPy.

## 2.1 Systems of linear equations

1. Represent a system as an augmented matrix `[A | b]`.
2. For 2-variable systems, plot each equation as a line. Show the three
   cases: one solution (lines cross), no solution (parallel lines) and
   infinitely many (the same line).

## 2.2 Matrices

3. Matrix addition, scalar multiplication and matrix–vector product, written
   with loops.
4. Matrix multiplication with three nested loops. Check that it is
   associative and distributive, and show it is **not** commutative.
5. Transpose. Verify `(AB)ᵀ = BᵀAᵀ`.
6. Identity matrix, plus a function that tests whether a matrix is symmetric.
7. Inverse of a 2×2 matrix from the closed-form formula.

## 2.3 Solving systems of linear equations

8. **Elementary row operations**: swap two rows, scale a row, add a multiple
   of one row to another.
9. **Gaussian elimination to row echelon form (REF)**, with pivoting.
10. **Reduced row echelon form (RREF)**.
11. Identify the pivot columns and the free variables.
12. **Particular plus general solution**: return `x_p` and a basis for the
    null space, so that every solution is `x_p + Σ λᵢ vᵢ`.
13. **The Minus-1 trick** for reading the null space off the RREF.
14. **Inverse by Gauss–Jordan**: reduce `[A | I]` to `[I | A⁻¹]`.
15. Least-squares solution through the normal equations
    `x = (AᵀA)⁻¹Aᵀb`. This is the preview of linear regression.

## 2.4 Vector spaces

16. A checker that tests the group or vector-space axioms on sample elements,
    for example closure and identity under `+`.
17. A subspace test: check that the zero vector is included and that the set
    is closed under `+` and scalar multiplication.

## 2.5 Linear independence

18. `is_linearly_independent(vectors)`: stack the vectors as columns, run
    your Gaussian elimination, and check that every column is a pivot column.
19. Find the coefficients of a linear combination that produces a given
    vector.

## 2.6 Basis and rank

20. Extract a **basis** from a spanning set (keep the pivot columns).
21. `rank(A)` from your REF. Verify that the column rank equals the row rank.
22. Check that the dimension of a subspace equals the size of its basis.

## 2.7 Linear mappings

23. Build the **transformation matrix** of a linear map from the images of
    the basis vectors.
24. **Change of basis**: compute `Ã = T⁻¹ A S` and verify that both versions
    map vectors the same way.
25. **Kernel (null space)** and **image (column space)**, each returned as a
    basis.
26. Verify the **rank–nullity theorem**: `dim ker + dim Im = n`.
27. Visualise 2D linear maps (rotation, shear, scaling, projection) by
    applying them to a grid or a unit square and plotting the result.

## 2.8 Affine spaces

28. Represent an affine subspace as a support point plus a direction space:
    `x₀ + span(U)`.
29. Show that the solution set of `Ax = b` is an affine subspace (this
    reuses #12).
30. Write an affine map `φ(x) = Ax + t` and plot it acting on a shape.
31. Optional: homogeneous coordinates, which turn an affine map into a single
    matrix.

## Projects

For larger projects built from these exercises, see
[exercises/README.md](exercises/README.md).

## Suggested order

Build **#8–#12 (the row-reduction toolkit) first.** Linear independence,
basis, rank, kernel, image and inverse all reuse it. After that, the later
sections each take only a few lines of code.
