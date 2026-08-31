import numpy as np


def _gauss_jordan_pivot(matrix, pivot_index):
    """Perform the sweep pivot used for active bound constraints."""
    matrix = matrix.copy()
    pivot = matrix[pivot_index, pivot_index]
    rows = np.arange(matrix.shape[0]) != pivot_index
    columns = np.arange(matrix.shape[1]) != pivot_index

    matrix[pivot_index, columns] /= pivot
    matrix[np.ix_(rows, columns)] -= np.outer(
        matrix[rows, pivot_index], matrix[pivot_index, columns]
    )
    matrix[rows, pivot_index] /= -pivot
    matrix[pivot_index, pivot_index] = 1.0 / pivot
    return matrix


def _complementary_pivot(vector, matrix):
    """Solve the complementary pivot problem for active bounds."""
    n_constraints = vector.size
    table = np.column_stack((matrix, vector))
    signs = np.ones(n_constraints)
    tolerance = np.finfo(float).eps

    for _ in range(100 * n_constraints):
        values = signs * table[:, -1]
        pivot_index = np.argmin(values)
        if values[pivot_index] >= -tolerance:
            break
        signs[pivot_index] *= -1
        table = _gauss_jordan_pivot(table, pivot_index)
    else:
        raise RuntimeError("The active-bound pivot problem did not converge")

    binding = signs < 0
    return -table[binding, -1], binding


def _finite_difference_jacobian(fun, parameters, residual, lower, upper):
    """Compute lsqnonlin-compatible one-sided finite differences."""
    jacobian = np.empty((residual.size, parameters.size))
    steps = np.sqrt(np.finfo(float).eps) * np.maximum(
        np.abs(parameters), 1.0
    )

    for index in range(parameters.size):
        if parameters[index] <= lower[index]:
            trial_value = min(parameters[index] + steps[index], upper[index])
        elif parameters[index] >= upper[index]:
            trial_value = max(parameters[index] - steps[index], lower[index])
        else:
            # Octave's forward-difference convention proceeds downwards.
            trial_value = parameters[index] - steps[index]
            if trial_value < lower[index] or trial_value > upper[index]:
                lower_room = parameters[index] - lower[index]
                upper_room = upper[index] - parameters[index]
                if lower_room > upper_room:
                    trial_value = max(
                        parameters[index] - steps[index], lower[index]
                    )
                else:
                    trial_value = min(
                        parameters[index] + steps[index], upper[index]
                    )

        trial = parameters.copy()
        trial[index] = trial_value
        jacobian[:, index] = (fun(trial) - residual) / (
            trial_value - parameters[index]
        )

    return jacobian


def lsqnonlin(fun, initial, lower, upper, max_iterations=500):
    """Run the bounded SVD Levenberg-Marquardt algorithm in-process."""
    machine_epsilon = np.finfo(float).eps
    active_tolerance = 200.0 * machine_epsilon
    function_tolerance = 1e-6
    damping_scales = (0.1, 1.0, 1e2, 1e4, 1e6)

    parameters = np.clip(np.asarray(initial, dtype=float), lower, upper)
    n_parameters = parameters.size
    constraint_matrix = np.column_stack(
        (np.eye(n_parameters), -np.eye(n_parameters))
    )
    constraint_offset = np.concatenate((-lower, upper))

    residual = fun(parameters)
    best_residual = residual.copy()
    best_parameters = parameters.copy()
    best_sum_squares = best_residual @ best_residual
    previous_damping = 1.0

    for _ in range(max_iterations):
        constraint_values = (
            constraint_matrix.T @ parameters + constraint_offset
        )
        active = constraint_values < active_tolerance
        if np.any(active):
            active_derivatives = constraint_matrix[:, active].T

        previous_parameters = best_parameters.copy()
        jacobian = _finite_difference_jacobian(
            fun, parameters, best_residual, lower, upper
        )
        target = -best_residual
        target_sum_squares = (
            1.0 - function_tolerance
        ) * best_sum_squares

        column_norms_squared = np.sum(jacobian * jacobian, axis=0)
        normalization = np.zeros(n_parameters)
        nonzero = column_norms_squared > 0
        normalization[nonzero] = 1.0 / np.sqrt(
            column_norms_squared[nonzero]
        )

        left_vectors, singular_values, right_vectors_t = np.linalg.svd(
            jacobian * normalization, full_matrices=False
        )
        right_vectors = right_vectors_t.T
        gradient = left_vectors.T @ target

        for damping_scale in damping_scales:
            damping = max(previous_damping * damping_scale, 1e-7)
            inverse_damped_values = 1.0 / np.sqrt(
                singular_values * singular_values + damping
            )
            change = (
                right_vectors @ (gradient * inverse_damped_values)
            ) * normalization

            if np.any(active):
                metric = (
                    (normalization[:, None] * right_vectors)
                    @ (
                        (inverse_damped_values**2)[:, None]
                        * right_vectors.T
                    )
                    * normalization[None, :]
                )
                constrained_change = metric @ active_derivatives.T
                multipliers, binding = _complementary_pivot(
                    active_derivatives @ change,
                    active_derivatives @ constrained_change,
                )
                change += constrained_change[:, binding] @ multipliers
                inactive = ~active
            else:
                inactive = np.ones(2 * n_parameters, dtype=bool)

            inactive_derivatives = constraint_matrix[:, inactive].T
            inactive_offsets = constraint_offset[inactive]
            constraint_change = inactive_derivatives @ change
            limiting = constraint_change < 0
            step_width = 1.0
            if np.any(limiting):
                step_width = min(
                    1.0,
                    np.min(
                        -(
                            inactive_offsets[limiting]
                            + inactive_derivatives[limiting]
                            @ previous_parameters
                        )
                        / constraint_change[limiting]
                    ),
                )

            parameters = np.clip(
                previous_parameters + step_width * change, lower, upper
            )
            residual = fun(parameters)
            sum_squares = residual @ residual

            if sum_squares < best_sum_squares:
                best_parameters = parameters.copy()
                best_residual = residual.copy()
                best_sum_squares = sum_squares
            if sum_squares < target_sum_squares:
                break

        previous_damping = damping
        if (
            sum_squares < machine_epsilon
            or sum_squares >= target_sum_squares
        ):
            break

    return best_parameters