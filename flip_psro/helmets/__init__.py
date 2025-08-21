import flip_psro.helmets.run_helmet as run_helmet

# Configure MLflow
def generate_results_matrix(
    matrix,
    helmet_name="defender_rewards",
    helmet_args={"output_format": "mean"},
    use_mlflow=False,
):
    """
    Generate a results matrix by running helmet for each element in the input matrix.

    Args:
        matrix: A 2D list or numpy array containing run IDs.

    Returns:
        A numpy array of the same shape as the input matrix, containing the results.
    """
    results = []
    for i in range(len(matrix)):
        row = []
        for j in range(len(matrix[i])):
            row.append(
                run_helmet.run_helmet(
                    run_id=str(matrix[i][j]),
                    helmet_name=helmet_name,
                    helmet_args=helmet_args,
                    use_mlflow=use_mlflow,
                )
            )
        results.append(row)
    return results
