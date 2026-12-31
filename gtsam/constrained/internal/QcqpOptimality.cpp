/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

// QcqpOptimality.cpp
// Global optimality conditions of a QCQP, shared by QcqpProblem::certify and
// RiemannianStaircaseOptimizer.
// Authors: Zhexin Xu, David M. Rosen, Avinash Subramanian

#include <gtsam/constrained/internal/QcqpOptimality.h>

#include <Eigen/QR>
#include <Eigen/SparseCholesky>
#include <map>
#include <stdexcept>
#include <utility>

namespace gtsam {
namespace internal {

namespace {

/* ************************************************************************* */
// Hessian of a quadratic residual, which a GreaterEqual descriptor negates.
// Only sym(A) contributes to trace(X' A X).
Matrix residualHessian(const QuadraticConstraint& constraint) {
  const bool negated =
      constraint.sense() == QuadraticConstraint::Sense::GreaterEqual;
  const Matrix& A = constraint.A();
  return (negated ? -1.0 : 1.0) * (A + A.transpose());
}

/* ************************************************************************* */
// Find multipliers delta for the constraints on one variable that turn one
// solution of the stationarity equation into another, because J' delta = 0, and
// that add a positive semidefinite P = sum_m delta_m Hessian(h_m) to the
// Hessian of the Lagrangian. This only tries the P closest to the identity, and
// returns zero if it has a negative eigenvalue.
Vector penaltyMultipliers(const NonlinearEqualityConstraints& constraints,
                          const std::vector<size_t>& indices,
                          const Matrix& nullSpace, DenseIndex dim) {
  // One vectorized Hessian per row of J, zero for linear constraints.
  Matrix hessians = Matrix::Zero(dim * dim, nullSpace.rows());
  DenseIndex row = 0;
  for (size_t m : indices) {
    if (const auto* quadratic =
            dynamic_cast<const QuadraticEqualityConstraintFactor*>(
                constraints[m].get())) {
      const Matrix H = residualHessian(quadratic->quadraticConstraint());
      hessians.col(row) = Eigen::Map<const Vector>(H.data(), H.size());
    }
    row += constraints[m]->dim();
  }

  // Least squares, with a ridge that excludes null vectors without curvature.
  const Matrix I = Matrix::Identity(dim, dim);
  const Matrix basis = hessians * nullSpace;
  Matrix gram = basis.transpose() * basis;
  gram.diagonal().array() += 1e-12 * hessians.squaredNorm();
  const Vector traces =
      basis.transpose() * Eigen::Map<const Vector>(I.data(), I.size());
  const Vector delta = nullSpace * gram.ldlt().solve(traces);

  const Vector P = hessians * delta;
  const Matrix shifted =
      Eigen::Map<const Matrix>(P.data(), dim, dim) + 1e-12 * I;
  if (shifted.llt().info() == Eigen::Success) return delta;
  return Vector::Zero(delta.size());
}

}  // namespace

/* ************************************************************************* */
void appendSymmetricBlock(const Eigen::Ref<const Matrix>& block, size_t row,
                          size_t column, Triplets* triplets) {
  const bool diagonal = row == column;
  for (DenseIndex r = 0; r < block.rows(); ++r) {
    for (DenseIndex c = diagonal ? r : 0; c < block.cols(); ++c) {
      const double value = block(r, c);
      if (value == 0.0) continue;
      const int i = static_cast<int>(row) + static_cast<int>(r);
      const int j = static_cast<int>(column) + static_cast<int>(c);
      triplets->emplace_back(i, j, value);
      if (i != j) triplets->emplace_back(j, i, value);
    }
  }
}

/* ************************************************************************* */
void appendMultiplierTerm(const QuadraticEqualityConstraintFactor& factor,
                          double lambda, size_t offset, Triplets* triplets) {
  const QuadraticConstraint& constraint = factor.quadraticConstraint();
  const double scale = 0.5 * lambda / constraint.sigma();
  appendSymmetricBlock(scale * residualHessian(constraint), offset, offset,
                       triplets);
}

/* ************************************************************************* */
LeastSquaresMultipliers leastSquaresMultipliers(
    const NonlinearEqualityConstraints& constraints, const Values& values,
    VectorValues costGradient, double rankTolerance, double penalty) {
  LeastSquaresMultipliers result;
  result.lambda.resize(constraints.size());
  result.residual = std::move(costGradient);

  // Unary constraints separate the problem by variable.
  std::map<Key, std::vector<size_t>> constraintsOnKey;
  for (size_t m = 0; m < constraints.size(); ++m) {
    if (constraints[m]->size() != 1) {
      throw std::invalid_argument(
          "leastSquaresMultipliers: equality constraints must be unary.");
    }
    constraintsOnKey[constraints[m]->front()].push_back(m);
  }

  for (const auto& [key, indices] : constraintsOnKey) {
    // The rows of J are the constraint gradients on this variable.
    Vector& residual = result.residual.at(key);
    Matrix J(0, residual.size());
    for (size_t m : indices) {
      std::vector<Matrix> H(1);
      constraints[m]->unwhitenedError(values, &H);
      J.conservativeResize(J.rows() + H[0].rows(), Eigen::NoChange);
      J.bottomRows(H[0].rows()) = H[0];
    }

    Eigen::CompleteOrthogonalDecomposition<Matrix> qr;
    qr.setThreshold(rankTolerance);
    qr.compute(J.transpose());
    Vector lambda = qr.solve(-residual);
    const DenseIndex nullity = J.rows() - qr.rank();
    if (nullity > 0) {
      result.independent = false;
      if (penalty > 0.0) {
        const Matrix nullSpace =
            qr.colsPermutation() * qr.matrixZ().transpose().rightCols(nullity);
        lambda += penalty *
                  penaltyMultipliers(constraints, indices, nullSpace, J.cols());
      }
    }
    residual += J.transpose() * lambda;

    // lambda' h = (sigma * lambda)' (h / sigma). A zero sigma is a hard
    // constraint, which whitening leaves alone.
    DenseIndex row = 0;
    for (size_t m : indices) {
      const Vector sigmas = constraints[m]->sigmas();
      const Vector scale = (sigmas.array() == 0.0).select(1.0, sigmas);
      result.lambda[m] = lambda.segment(row, scale.size()).cwiseProduct(scale);
      row += scale.size();
    }
  }
  return result;
}

/* ************************************************************************* */
bool isPositiveSemidefinite(const Eigen::SparseMatrix<double>& S,
                            double tolerance) {
  Eigen::SparseMatrix<double> shifted = S;
  for (int k = 0; k < shifted.rows(); ++k) {
    shifted.coeffRef(k, k) += tolerance;
  }
  shifted.makeCompressed();
  // Cholesky does not report NaN pivots as a failure.
  if (!shifted.coeffs().allFinite()) return false;
  const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> cholesky(shifted);
  return cholesky.info() == Eigen::Success;
}

}  // namespace internal
}  // namespace gtsam
