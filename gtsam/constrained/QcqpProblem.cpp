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
#include <gtsam/linear/GaussianFactorGraph.h>

#include <Eigen/QR>
#include <Eigen/SparseCholesky>
#include <limits>
#include <map>

namespace gtsam {
namespace {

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
// Solve K lambda = -gradient by least squares, separately for every variable.
// Column m of K is the gradient (A_m + A_m') x + 2 a_m of constraint m. On
// return, gradient holds what is left: gradient + K lambda.
Vector leastSquaresMultipliers(const NonlinearEqualityConstraints& constraints,
                               const VectorValues& x, VectorValues* gradient) {
  Vector multipliers(constraints.size());
  for (const auto& [key, indices] : VariableIndex(constraints)) {
    Matrix K(x.at(key).size(), indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
      const auto& c = quadraticConstraint(*constraints[indices[i]]);
      K.col(i) = (c.A() + c.A().transpose()) * x.at(key) + 2.0 * c.a();
    }

    // Redundant constraints give dependent columns, up to errors in x. Ignore
    // pivots below 1e-4 of the largest, and take the shortest solution.
    Eigen::CompleteOrthogonalDecomposition<Matrix> solver;
    solver.setThreshold(1e-4);
    solver.compute(K);
    const Vector lambda = solver.solve(-gradient->at(key));
    gradient->at(key) += K * lambda;
    for (size_t i = 0; i < indices.size(); ++i) {
      multipliers(indices[i]) = lambda(i);
    }
  }
  return multipliers;
}

/* ************************************************************************* */
// Build S = Q + sum_m lambda_m (A_m + A_m'), with one block per entry of x.
Eigen::SparseMatrix<double> buildCertificateMatrix(const QcqpProblem& problem,
                                                   const VectorValues& x,
                                                   const Vector& multipliers) {
  std::map<Key, size_t> offsets;
  size_t dim = 0;
  for (const auto& [key, value] : x) {
    offsets[key] = dim;
    dim += value.size();
  }

  // Blocks that are added at the same place are summed.
  std::vector<Eigen::Triplet<double>> entries;
  const auto addBlock = [&](Key row, Key column, const Matrix& block) {
    for (DenseIndex i = 0; i < block.rows(); ++i) {
      for (DenseIndex j = 0; j < block.cols(); ++j) {
        if (block(i, j) == 0.0) continue;
        entries.emplace_back(offsets[row] + i, offsets[column] + j,
                             block(i, j));
      }
    }
  };

  for (const auto& factor : problem.costs()) {
    const auto* cost = dynamic_cast<const QpCost*>(factor.get());
    if (!cost) {
      throw std::invalid_argument(
          "QcqpProblem::certify: every cost must be a QpCost.");
    }
    const KeyVector& keys = cost->keys();
    const SymmetricBlockMatrix& Q = cost->hessianFactor().info();
    for (size_t i = 0; i < keys.size(); ++i) {
      for (size_t j = 0; j < keys.size(); ++j) {
        addBlock(keys[i], keys[j], Q.block(i, j));
      }
    }
  }
  for (size_t m = 0; m < problem.eConstraints().size(); ++m) {
    const auto& c = quadraticConstraint(*problem.eConstraints()[m]);
    addBlock(c.key(), c.key(), multipliers(m) * (c.A() + c.A().transpose()));
  }

  Eigen::SparseMatrix<double> S(dim, dim);
  S.setFromTriplets(entries.begin(), entries.end());
  return S;
}

/* ************************************************************************* */
// Test S by a Cholesky factorization of S + epsilon I, which fails if S has an
// eigenvalue below -epsilon.
bool isPositiveSemidefinite(const Eigen::SparseMatrix<double>& S,
                            double epsilon) {
  // Cholesky does not report NaN as a failure.
  if (!S.coeffs().allFinite()) return false;
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> cholesky;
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

  // A vector variable is stored as a Vector or as a one-column Matrix.
  VectorValues x;
  for (const auto& [key, v] : candidate.extract<Vector>()) x.insert(key, v);
  for (const auto& [key, v] : candidate.extract<Matrix>()) {
    if (v.cols() != 1) {
      throw std::invalid_argument(
          "QcqpProblem::certify: matrix variables are not supported.");
    }
    x.insert(key, v);
  }

  // 2. Multipliers: K lambda = -(Q x - g). Entries without costs stay zero.
  VectorValues gradient = VectorValues::Zero(x);
  gradient.update(costs_.linearize(candidate)->gradientAtZero());
  result.multipliers = leastSquaresMultipliers(eqConstraints_, x, &gradient);
  result.stationarityResidual = maxAbs(gradient.vector());

  // 3. Curvature: S = Q + sum_m lambda_m (A_m + A_m') has no negative
  // eigenvalue.
  const auto S = buildCertificateMatrix(*this, x, result.multipliers);
  result.positiveSemidefinite =
      isPositiveSemidefinite(S, tolerances.dualFeasibility);

  result.certified = result.primalResidual <= tolerances.primalFeasibility &&
                     result.stationarityResidual <= tolerances.stationarity &&
                     result.positiveSemidefinite;
  return result;
}

}  // namespace gtsam
