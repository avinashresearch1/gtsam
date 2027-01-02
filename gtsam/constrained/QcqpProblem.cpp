/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * @file    QcqpProblem.cpp
 * @brief   QCQP problem implementations.
 * @author  Frank Dellaert
 */

#include <gtsam/constrained/QcqpProblem.h>
#include <gtsam/inference/VariableIndex.h>

#include <Eigen/QR>
#include <Eigen/SparseCholesky>
#include <limits>
#include <map>

namespace gtsam {
namespace {

using SparseMatrix = Eigen::SparseMatrix<double>;
using Triplets = std::vector<Eigen::Triplet<double>>;
// Offset and size of every variable in the vector x that stacks them.
using Segments = std::map<Key, std::pair<DenseIndex, DenseIndex>>;

/* ************************************************************************* */
// Largest absolute entry. It is infinite if an entry is NaN, to fail any check.
double maxAbs(const Vector& v) {
  return v.allFinite() ? v.lpNorm<Eigen::Infinity>()
                       : std::numeric_limits<double>::infinity();
}

/* ************************************************************************* */
// The matrices A, a and b behind a constraint x' A x + 2 a' x = b.
const QuadraticConstraint& quadraticConstraint(
    const NonlinearEqualityConstraint& constraint) {
  const auto* quadratic =
      dynamic_cast<const QuadraticEqualityConstraintFactor*>(&constraint);
  if (!quadratic) {
    throw std::invalid_argument(
        "QcqpProblem::certify: every constraint must be quadratic.");
  }
  return quadratic->quadraticConstraint();
}

/* ************************************************************************* */
// Stack the variables into x. Each is a Vector or a one-column Matrix.
std::pair<Vector, Segments> stackVariables(const Values& candidate) {
  std::map<Key, Vector> values = candidate.extract<Vector>();
  for (const auto& [key, matrix] : candidate.extract<Matrix>()) {
    if (matrix.cols() == 1) values.emplace(key, matrix);
  }
  Vector x(candidate.dim());
  Segments segments;
  DenseIndex offset = 0;
  for (const auto& [key, value] : values) {
    x.segment(offset, value.size()) = value;
    segments[key] = {offset, value.size()};
    offset += value.size();
  }
  if (offset != x.size()) {
    throw std::invalid_argument(
        "QcqpProblem::certify: values must be Vector or one-column Matrix.");
  }
  return {x, segments};
}

/* ************************************************************************* */
// Append the nonzero entries of a block that starts at (row, column).
void appendBlock(const Matrix& block, DenseIndex row, DenseIndex column,
                 Triplets* entries) {
  for (DenseIndex i = 0; i < block.rows(); ++i) {
    for (DenseIndex j = 0; j < block.cols(); ++j) {
      if (block(i, j) == 0.0) continue;
      entries->emplace_back(row + i, column + j, block(i, j));
    }
  }
}

/* ************************************************************************* */
// Sum the costs to f(x) = 0.5 x' Q x - g' x + c. Returns Q and g.
std::pair<SparseMatrix, Vector> buildCostMatrix(
    const NonlinearFactorGraph& costs, const Segments& segments,
    DenseIndex dim) {
  Triplets entries;
  Vector g = Vector::Zero(dim);
  for (const auto& factor : costs) {
    const auto* cost = dynamic_cast<const QpCost*>(factor.get());
    if (!cost) {
      throw std::invalid_argument(
          "QcqpProblem::certify: every cost must be a QpCost.");
    }
    const KeyVector& keys = cost->keys();
    const SymmetricBlockMatrix& info = cost->hessianFactor().info();
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto [row, size] = segments.at(keys[i]);
      if (size != info.getDim(i)) {
        throw std::invalid_argument(
            "QcqpProblem::certify: a variable and its cost differ in size.");
      }
      // The blocks of info are [Q g; g' c].
      g.segment(row, size) += info.block(i, keys.size());
      for (size_t j = 0; j < keys.size(); ++j) {
        const auto column = segments.at(keys[j]).first;
        appendBlock(info.block(i, j), row, column, &entries);
      }
    }
  }
  SparseMatrix Q(dim, dim);
  Q.setFromTriplets(entries.begin(), entries.end());
  return {std::move(Q), std::move(g)};
}

/* ************************************************************************* */
// Solve K lambda = -costGradient by least squares, one variable at a time.
// Column m of K is the gradient (A_m + A_m') x + 2 a_m of constraint m. Returns
// lambda and costGradient + K lambda, the gradient of the Lagrangian in x.
std::pair<Vector, Vector> leastSquaresMultipliers(
    const NonlinearEqualityConstraints& constraints, const Segments& segments,
    const Vector& x, const Vector& costGradient, double rankTolerance) {
  Vector multipliers(constraints.size());
  Vector lagrangianGradient = costGradient;
  for (const auto& [key, indices] : VariableIndex(constraints)) {
    const auto [offset, size] = segments.at(key);
    Matrix K(size, indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
      const auto& c = quadraticConstraint(*constraints[indices[i]]);
      K.col(i) =
          (c.A() + c.A().transpose()) * x.segment(offset, size) + 2.0 * c.a();
    }

    // Redundant constraints give dependent columns, up to errors in x. Ignore
    // relatively small pivots, and take the shortest solution.
    Eigen::CompleteOrthogonalDecomposition<Matrix> solver;
    solver.setThreshold(rankTolerance);
    solver.compute(K);
    const Vector lambda = solver.solve(-costGradient.segment(offset, size));
    lagrangianGradient.segment(offset, size) += K * lambda;
    for (size_t i = 0; i < indices.size(); ++i) {
      multipliers(indices[i]) = lambda(i);
    }
  }
  return {multipliers, lagrangianGradient};
}

/* ************************************************************************* */
// Build S = Q + sum_m lambda_m (A_m + A_m').
SparseMatrix buildCertificateMatrix(
    const SparseMatrix& Q, const NonlinearEqualityConstraints& constraints,
    const Segments& segments, const Vector& lambda) {
  Triplets entries;
  for (size_t m = 0; m < constraints.size(); ++m) {
    const auto& c = quadraticConstraint(*constraints[m]);
    const auto offset = segments.at(c.key()).first;
    appendBlock(lambda(m) * (c.A() + c.A().transpose()), offset, offset,
                &entries);
  }
  SparseMatrix sum(Q.rows(), Q.cols());
  sum.setFromTriplets(entries.begin(), entries.end());
  return Q + sum;
}

/* ************************************************************************* */
// Test S by a Cholesky factorization of S + epsilon I, which fails if S has an
// eigenvalue below -epsilon.
bool isPositiveSemidefinite(const SparseMatrix& S, double epsilon) {
  // Cholesky does not report NaN as a failure.
  if (!S.coeffs().allFinite()) return false;
  Eigen::SimplicialLLT<SparseMatrix> cholesky;
  cholesky.setShift(epsilon);
  return cholesky.compute(S).info() == Eigen::Success;
}

}  // namespace

/* ************************************************************************* */
QcqpProblem::QcqpProblem(const NonlinearFactorGraph& graph,
                         size_t columnDimension,
                         bool useRedundantConstraints) {
  if (columnDimension == 0) {
    throw std::invalid_argument(
        "QcqpProblem: columnDimension must be positive.");
  }

  // D=1 uses a distinct vector representation. Redundant constraints
  // have their own provider contract with no guarantee across ranks.
  if (columnDimension > 1 && !useRedundantConstraints) {
    minimumRank_ = columnDimension;
  }
  QcqpVariableConstraints variableConstraints;
  QcqpVariableConstraints redundantConstraints;
  for (const auto& factor : graph) {
    if (!factor) continue;

    factor->qcqpFactors(costs_, eqConstraints_, variableConstraints,
                        columnDimension);
    if (isRankIndependent()) {
      const auto* provider =
          dynamic_cast<const RankIndependentQcqpProvider*>(factor.get());
      if (!provider || !provider->isRankIndependent()) minimumRank_ = 0;
    }
    if (useRedundantConstraints) {
      const auto* provider =
          dynamic_cast<const RedundantQcqpProvider*>(factor.get());
      if (provider) {
        provider->appendRedundantConstraints(columnDimension,
                                              redundantConstraints);
      }
    }
  }
  eqConstraints_.add(variableConstraints.constraints());
  eqConstraints_.add(redundantConstraints.constraints());
}

/* ************************************************************************* */
QcqpProblem::shared_ptr QcqpProblem::withColumnDimension(
    size_t columnDim) const {
  if (!isRankIndependent() || columnDim < minimumRank_) {
    throw std::invalid_argument(
        "QcqpProblem: cannot reuse this lowering at the requested rank.");
  }
  auto result = std::make_shared<QcqpProblem>();
  result->minimumRank_ = minimumRank_;
  result->costs_.reserve(costs_.size());
  for (const auto& factor : costs_) {
    const auto* cost = dynamic_cast<const QpCost*>(factor.get());
    if (!cost) {
      throw std::invalid_argument("QcqpProblem: expected a row-space QpCost.");
    }
    result->costs_.push_back(cost->withColumnDimension(columnDim));
  }
  result->eqConstraints_ = eqConstraints_;
  result->ineqConstraints_ = ineqConstraints_;
  return result;
}

/* ************************************************************************* */
void QcqpProblem::addConstraint(const LinearConstraint& constraint) {
  minimumRank_ = 0;
  if (constraint.isEquality()) {
    eqConstraints_.push_back(constraint.createEqualityFactor());
  } else {
    ineqConstraints_.push_back(constraint.createInequalityFactor());
  }
}

/* ************************************************************************* */
void QcqpProblem::addConstraint(const QuadraticConstraint& constraint) {
  minimumRank_ = 0;
  if (constraint.isEquality()) {
    eqConstraints_.push_back(constraint.createEqualityFactor());
  } else {
    ineqConstraints_.push_back(constraint.createInequalityFactor());
  }
}

/* ************************************************************************* */
QcqpCertificate QcqpProblem::certify(
    const Values& candidate,
    const QcqpCertificateTolerances& tolerances) const {
  if (!ineqConstraints_.empty()) {
    throw std::invalid_argument(
        "QcqpProblem::certify: inequality constraints are not supported.");
  }
  QcqpCertificate result;

  // 1. Feasibility: x' A_m x + 2 a_m' x = b_m.
  result.primalResidual =
      maxAbs(eqConstraints_.violationVector(candidate, false));

  // 2. Stationarity: find lambda with (Q x - g) + K lambda = 0.
  const auto [x, segments] = stackVariables(candidate);
  const auto [Q, g] = buildCostMatrix(costs_, segments, x.size());
  const Vector costGradient = Q * x - g;
  const auto [lambda, lagrangianGradient] = leastSquaresMultipliers(
      eqConstraints_, segments, x, costGradient, tolerances.rank);
  result.multipliers = lambda;
  result.stationarityResidual = maxAbs(lagrangianGradient);

  // 3. Curvature: S = Q + sum_m lambda_m (A_m + A_m') is positive semidefinite.
  const SparseMatrix S =
      buildCertificateMatrix(Q, eqConstraints_, segments, lambda);
  result.positiveSemidefinite =
      isPositiveSemidefinite(S, tolerances.dualFeasibility);

  result.certified = result.primalResidual <= tolerances.primalFeasibility &&
                     result.stationarityResidual <= tolerances.stationarity &&
                     result.positiveSemidefinite;
  return result;
}

}  // namespace gtsam
