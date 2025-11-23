import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from surprise import Dataset, Reader, KNNBasic, SVD
from surprise.model_selection import train_test_split, cross_validate
from surprise import accuracy


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_ratings_small(path: str = "ratings_small.csv"):
    """
    Load the Kaggle MovieLens ratings_small.csv file and convert it
    into a Surprise Dataset object.

    The CSV is expected to have the columns:
      userId, movieId, rating, timestamp
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Please place ratings_small.csv in the same folder as this script."
        )

    print("=== Loading ratings_small.csv ===")
    ratings = pd.read_csv(path)

    df = ratings[["userId", "movieId", "rating"]].dropna()

    num_ratings = len(df)
    num_users = df["userId"].nunique()
    num_items = df["movieId"].nunique()
    min_rating = float(df["rating"].min())
    max_rating = float(df["rating"].max())

    print(f"Number of ratings : {num_ratings}")
    print(f"Number of users   : {num_users}")
    print(f"Number of movies  : {num_items}")
    print(f"Rating range      : [{min_rating}, {max_rating}]")

    reader = Reader(rating_scale=(min_rating, max_rating))
    data = Dataset.load_from_df(df[["userId", "movieId", "rating"]], reader)

    return data, df, (min_rating, max_rating)


# ----------------------------------------------------------------------
# Helper: pretty-print cross-validation results
# ----------------------------------------------------------------------
def summarize_cv_result(name, cv_result):
    """
    Given cross_validate() result, print mean RMSE and MAE.
    """
    rmse_list = cv_result["test_rmse"]
    mae_list = cv_result["test_mae"]
    mean_rmse = sum(rmse_list) / len(rmse_list)
    mean_mae = sum(mae_list) / len(mae_list)

    print(f"{name}:")
    print(f"  RMSE (5-fold mean) = {mean_rmse:.4f}")
    print(f"  MAE  (5-fold mean) = {mean_mae:.4f}")
    return mean_rmse, mean_mae


# ----------------------------------------------------------------------
# KNN evaluation for different K
# ----------------------------------------------------------------------
def evaluate_knn_for_k(trainset, testset, k_values, user_based, sim_name="cosine"):
    """
    Evaluate KNNBasic (Surprise) for a list of neighbor sizes k_values.

    Returns:
        rmses: list of RMSE values for each K in k_values (on the test set).
    """
    algo_name = "User-based" if user_based else "Item-based"
    print("\n============================================")
    print(f"{algo_name} collaborative filtering (similarity = {sim_name})")
    print("Impact of K on test RMSE")
    print("============================================")

    rmses = []

    for k in k_values:
        print(f"\n--- {algo_name} CF with K = {k} ---")
        sim_options = {
            "name": sim_name,
            "user_based": user_based,
        }
        algo = KNNBasic(k=k, min_k=1, sim_options=sim_options)

        algo.fit(trainset)
        predictions_test = algo.test(testset)
        rmse_test = accuracy.rmse(predictions_test, verbose=False)
        print(f"Test RMSE = {rmse_test:.4f}")

        rmses.append(rmse_test)

    return rmses


def find_best_k(k_values, rmses):
    """
    Given a list of k values and corresponding RMSEs, return
    (best_k, best_rmse).
    """
    if not k_values or not rmses or len(k_values) != len(rmses):
        raise ValueError("k_values and rmses must be non-empty lists of the same length.")
    best_index = min(range(len(rmses)), key=lambda i: rmses[i])
    return k_values[best_index], rmses[best_index]


def plot_rmse_vs_k(k_values, rmse_user, rmse_item, output_path="task2_rmse_vs_k.png"):
    """
    Plot RMSE vs K for both user-based and item-based CF and save to a PNG file.
    """
    plt.figure()
    plt.plot(k_values, rmse_user, marker="o", label="User-based CF")
    plt.plot(k_values, rmse_item, marker="s", label="Item-based CF")
    plt.xlabel("Number of neighbors K")
    plt.ylabel("RMSE on test set")
    plt.title("RMSE vs K for User-based and Item-based CF (cosine similarity)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"\nSaved RMSE vs K plot to '{output_path}'.")


def plot_similarity_rmse(sim_names, rmse_user, rmse_item, output_path="task2_similarity_rmse.png"):
    """
    Plot RMSE vs similarity metric for user-based and item-based CF.
    """
    x = range(len(sim_names))

    plt.figure()
    plt.plot(x, rmse_user, marker="o", label="User-based CF")
    plt.plot(x, rmse_item, marker="s", label="Item-based CF")
    plt.xticks(x, sim_names)
    plt.xlabel("Similarity metric")
    plt.ylabel("RMSE (5-fold mean)")
    plt.title("Impact of similarity metrics on User/Item-based CF")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved similarity vs RMSE plot to '{output_path}'.")


def main():
    data, df, rating_range = load_ratings_small("ratings_small.csv")

    # ------------------------------------------------------------------
    # 2) Part (c) and (d): 5-fold CV for PMF, User-based CF, Item-based CF
    # ------------------------------------------------------------------
    print("\n=== 5-fold cross-validation for PMF, User-based CF, Item-based CF ===")
    algo_pmf = SVD()
    cv_pmf = cross_validate(
        algo_pmf,
        data,
        measures=["RMSE", "MAE"],
        cv=5,
        verbose=True,
        n_jobs=1,
    )
    pmf_rmse, pmf_mae = summarize_cv_result("PMF (SVD)", cv_pmf)

    algo_ubcf = KNNBasic(sim_options={"name": "cosine", "user_based": True})
    cv_ubcf = cross_validate(
        algo_ubcf,
        data,
        measures=["RMSE", "MAE"],
        cv=5,
        verbose=True,
        n_jobs=1,
    )
    ubcf_rmse, ubcf_mae = summarize_cv_result("User-based CF (cosine)", cv_ubcf)
    algo_ibcf = KNNBasic(sim_options={"name": "cosine", "user_based": False})
    cv_ibcf = cross_validate(
        algo_ibcf,
        data,
        measures=["RMSE", "MAE"],
        cv=5,
        verbose=True,
        n_jobs=1,
    )
    ibcf_rmse, ibcf_mae = summarize_cv_result("Item-based CF (cosine)", cv_ibcf)

    print("\n=== Comparison of PMF vs User-based vs Item-based (mean over 5 folds) ===")
    print(f"PMF (SVD):           RMSE={pmf_rmse:.4f}, MAE={pmf_mae:.4f}")
    print(f"User-based CF:       RMSE={ubcf_rmse:.4f}, MAE={ubcf_mae:.4f}")
    print(f"Item-based CF:       RMSE={ibcf_rmse:.4f}, MAE={ibcf_mae:.4f}")

    # ------------------------------------------------------------------
    # 3) Part (e): impact of cosine / msd / pearson similarities
    # ------------------------------------------------------------------
    print("\n=== Examining impact of similarity metrics (cosine, msd, pearson) ===")
    sim_names = ["cosine", "msd", "pearson"]
    results_user = {}
    results_item = {}

    rmse_user_sims = []
    rmse_item_sims = []

    for sim in sim_names:
        print(f"\n--- User-based CF with similarity = {sim} ---")
        algo_u = KNNBasic(sim_options={"name": sim, "user_based": True})
        cv_u = cross_validate(
            algo_u, data, measures=["RMSE", "MAE"], cv=5, verbose=True, n_jobs=1
        )
        u_rmse, u_mae = summarize_cv_result(f"User-based CF ({sim})", cv_u)
        results_user[sim] = (u_rmse, u_mae)
        rmse_user_sims.append(u_rmse)

        print(f"\n--- Item-based CF with similarity = {sim} ---")
        algo_i = KNNBasic(sim_options={"name": sim, "user_based": False})
        cv_i = cross_validate(
            algo_i, data, measures=["RMSE", "MAE"], cv=5, verbose=True, n_jobs=1
        )
        i_rmse, i_mae = summarize_cv_result(f"Item-based CF ({sim})", cv_i)
        results_item[sim] = (i_rmse, i_mae)
        rmse_item_sims.append(i_rmse)

    print("\n=== Summary: impact of similarity metrics on User/Item-based CF ===")
    for sim in sim_names:
        u_rmse, u_mae = results_user[sim]
        i_rmse, i_mae = results_item[sim]
        print(
            f"Similarity = {sim:8s} | "
            f"User-based: RMSE={u_rmse:.4f}, MAE={u_mae:.4f} | "
            f"Item-based: RMSE={i_rmse:.4f}, MAE={i_mae:.4f}"
        )

    plot_similarity_rmse(sim_names, rmse_user_sims, rmse_item_sims,
                         output_path="task2_similarity_rmse.png")

    # ------------------------------------------------------------------
    # 4) Part (f) and (g): impact of number of neighbors K
    # ------------------------------------------------------------------
    print("\n=== Examining impact of number of neighbors K (cosine similarity) ===")
    # For K experiments, we use a single train/test split (80/20).
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    print(f"Train ratings: {trainset.n_ratings}")
    print(f"Test ratings : {len(testset)}")

    k_values = [5, 10, 20, 40, 80]

    rmse_user_k = evaluate_knn_for_k(
        trainset, testset, k_values, user_based=True, sim_name="cosine"
    )
    rmse_item_k = evaluate_knn_for_k(
        trainset, testset, k_values, user_based=False, sim_name="cosine"
    )
    best_k_user, best_rmse_user = find_best_k(k_values, rmse_user_k)
    best_k_item, best_rmse_item = find_best_k(k_values, rmse_item_k)

    print("\n============================================")
    print("Best K summary (based on test RMSE, cosine similarity)")
    print("============================================")
    print(f"User-based CF: best K = {best_k_user}, RMSE = {best_rmse_user:.4f}")
    print(f"Item-based CF: best K = {best_k_item}, RMSE = {best_rmse_item:.4f}")

    if best_k_user == best_k_item:
        print("The best K is the SAME for user-based and item-based CF.")
    else:
        print("The best K is DIFFERENT for user-based and item-based CF.")

    if best_rmse_user < best_rmse_item:
        print("User-based CF achieves lower RMSE than item-based CF at its best K.")
    elif best_rmse_user > best_rmse_item:
        print("Item-based CF achieves lower RMSE than user-based CF at its best K.")
    else:
        print("User-based and item-based CF achieve the same RMSE at their best K.")

    plot_rmse_vs_k(k_values, rmse_user_k, rmse_item_k, output_path="task2_rmse_vs_k.png")

    print("\n=== Task 2 experiments finished ===")
    print("You can now use the printed RMSE/MAE values and the saved plots")
    print("in your PDF report to answer all Task 2 questions (c)–(g).")


if __name__ == "__main__":
    main()
