import numpy as np
import pandas as pd

# Saaty Random Index (RI) values for matrix sizes n = 1..10
RI_TABLE = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


def validate_pairwise_matrix(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Pairwise matrix must be square.")
    n = arr.shape[0]
    if n < 2:
        raise ValueError("Pairwise matrix must have at least 2 items.")
    if np.any(arr <= 0) or not np.all(np.isfinite(arr)):
        raise ValueError("Pairwise matrix entries must be positive finite numbers.")
    return arr


def calculate_ahp_weights(matrix: np.ndarray) -> dict:
    """
    Computes AHP priority weights via the principal eigenvector method
    and Saaty's Consistency Ratio (CR < 0.10 = consistent).
    """
    A = validate_pairwise_matrix(matrix)
    n = A.shape[0]

    eigenvalues, eigenvectors = np.linalg.eig(A)
    max_idx = int(np.argmax(np.real(eigenvalues)))
    lambda_max = float(np.real(eigenvalues[max_idx]))

    principal_vec = np.abs(np.real(eigenvectors[:, max_idx]))
    weights = principal_vec / np.sum(principal_vec)

    if n <= 2:
        ci = 0.0
        cr = 0.0
    else:
        ci = (lambda_max - n) / (n - 1)
        ri = RI_TABLE.get(n, 1.49)
        cr = ci / ri if ri > 0 else 0.0

    return {
        "weights": weights,
        "lambda_max": lambda_max,
        "ci": ci,
        "cr": cr,
        "is_consistent": cr < 0.10,
    }


def score_suppliers_direct(
    scores_df: pd.DataFrame,
    criteria: list[str],
    weights: np.ndarray,
) -> pd.DataFrame:
    """
    Mode A (Direct): scores_df has 'Supplier' plus numeric criterion columns (0-1 or 0-100).
    """
    weights = np.asarray(weights, dtype=float)
    if len(criteria) != len(weights):
        raise ValueError("Criteria count must match weights length.")

    result = scores_df.copy()
    matrix = result[criteria].to_numpy(dtype=float)
    totals = matrix @ weights

    result["Weighted Score"] = np.round(totals, 4)
    result["Rank"] = (
        result["Weighted Score"].rank(ascending=False, method="min").astype(int)
    )
    return result.sort_values(
        by=["Rank", "Weighted Score"], ascending=[True, False]
    ).reset_index(drop=True)


def score_suppliers_pairwise(
    suppliers: list[str],
    criteria: list[str],
    criteria_weights: np.ndarray,
    supplier_matrices: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    Mode B (Full Two-Level AHP): computes local supplier weights per criterion
    from pairwise matrices, checks CR for each matrix, then aggregates globally.
    """
    criteria_weights = np.asarray(criteria_weights, dtype=float)
    if len(criteria) != len(criteria_weights):
        raise ValueError("Criteria count must match criteria_weights length.")

    local_weights_by_criterion: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict] = {}

    for criterion in criteria:
        if criterion not in supplier_matrices:
            raise ValueError(f"Missing pairwise matrix for criterion: {criterion}")
        res = calculate_ahp_weights(supplier_matrices[criterion])
        local_weights_by_criterion[criterion] = res["weights"]
        diagnostics[criterion] = res

    data = {"Supplier": suppliers}
    global_scores = np.zeros(len(suppliers), dtype=float)

    for idx, criterion in enumerate(criteria):
        local_w = local_weights_by_criterion[criterion]
        data[criterion] = np.round(local_w, 4)
        global_scores += local_w * criteria_weights[idx]

    df = pd.DataFrame(data)
    df["Weighted Score"] = np.round(global_scores, 4)
    df["Rank"] = df["Weighted Score"].rank(ascending=False, method="min").astype(int)
    df = df.sort_values(
        by=["Rank", "Weighted Score"], ascending=[True, False]
    ).reset_index(drop=True)
    return df, diagnostics
