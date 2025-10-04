# KMeans from scratch (no scikit-learn required)
import pandas as pd
import numpy as np
import os

def load_data(local_path="Mall_Customers.csv"):
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
        print(f"Loaded dataset from {local_path}")
    else:
        print(f"Warning: {local_path} not found. Generating sample data.")
        # generate tiny sample similar to Mall dataset (CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100))
        df = pd.DataFrame({
            "CustomerID": range(1, 21),
            "Gender": np.random.choice(["Male","Female"], size=20),
            "Age": np.random.randint(18, 60, size=20),
            "Annual Income (k$)": np.random.randint(15, 137, size=20),
            "Spending Score (1-100)": np.random.randint(1, 101, size=20)
        })
    return df

def wcss_for_range(X, kmin=1, kmax=10, seed=42):
    """Compute WCSS (sum of squared distances to cluster centers) for different k"""
    np.random.seed(seed)
    wcss = []
    for k in range(kmin, kmax+1):
        _, inertia = kmeans(X, k, return_inertia=True, seed=seed, max_iter=200)
        wcss.append(inertia)
    return wcss

def kmeans(X, k, seed=42, max_iter=300, tol=1e-4, return_inertia=False):
    """Simple KMeans implementation using numpy.
       X: 2D numpy array (n_samples, n_features)
       returns: labels, and optionally inertia (WCSS)
    """
    n, d = X.shape
    rng = np.random.default_rng(seed)
    # initialize centroids: choose k distinct points
    idx = rng.choice(n, size=k, replace=False)
    centroids = X[idx].astype(float)

    labels = np.zeros(n, dtype=int)
    for it in range(max_iter):
        # assign
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)  # (n, k)
        new_labels = np.argmin(dists, axis=1)

        # update
        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            members = X[new_labels == j]
            if len(members) == 0:
                # reinitialize empty cluster to random point
                new_centroids[j] = X[rng.integers(0, n)]
            else:
                new_centroids[j] = members.mean(axis=0)

        # convergence check (centroid movement)
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        labels = new_labels
        if shift <= tol:
            break

    # inertia: sum of squared distances to centroids
    inertia = np.sum((X - centroids[labels])**2)
    if return_inertia:
        return labels, inertia
    else:
        return labels, centroids

def main():
    df = load_data("Mall_Customers.csv")  # change name if needed

    # Choose features: Annual Income and Spending Score
    required_cols = ['Annual Income (k$)', 'Spending Score (1–100)']
    # handle possible alternate column names
    alt_names = {
        'Annual Income (k$)': ['Annual Income (k$)', 'Annual Income (k$) ' , 'Annual Income', 'Annual Income (k$)'],
        'Spending Score (1–100)': ['Spending Score (1–100)', 'Spending Score', 'Spending Score (1–100)']
    }
    # try to find columns in df
    found_cols = []
    for target, options in alt_names.items():
        for opt in options:
            if opt in df.columns:
                found_cols.append(opt)
                break
    if len(found_cols) < 2:
        # try by inspecting columns
        print("Could not find expected column names exactly; available columns:", list(df.columns))
        # fallback: pick the last two numeric columns
        numeric_cols = df.select_dtypes(np.number).columns.tolist()
        if len(numeric_cols) >= 2:
            found_cols = numeric_cols[-2:]
            print("Using numeric columns as features:", found_cols)
        else:
            raise RuntimeError("Couldn't find suitable numeric feature columns to cluster.")
    X = df[found_cols].values.astype(float)

    # show WCSS for k=1..10 (Elbow information)
    print("\nComputing WCSS for k = 1..10 (this may take a few seconds)...")
    wcss = wcss_for_range(X, 1, min(10, len(X)-1), seed=1)
    for i, val in enumerate(wcss, start=1):
        print(f"k={i}  WCSS={val:.2f}")

    # choose k (you can change this after checking WCSS). Commonly 3-6.
    k = 5
    print(f"\nRunning KMeans with k={k} ...")
    labels, centroids = kmeans(X, k, seed=2)
    df['KMeans_Cluster'] = labels

    # print cluster sizes and centroids
    sizes = df['KMeans_Cluster'].value_counts().sort_index()
    print("\nCluster sizes:")
    for lab, cnt in sizes.items():
        print(f" Cluster {lab}: {cnt} items")
    print("\nCluster centroids (feature order = {}):".format(found_cols))
    for i, c in enumerate(centroids):
        print(f" Centroid {i}: {c}")

    # show sample rows per cluster
    for lab in sorted(df['KMeans_Cluster'].unique()):
        print(f"\n--- Cluster {lab} sample (up to 5 rows) ---")
        print(df[df['KMeans_Cluster']==lab].head(5).to_string(index=False))

    # save results
    out_name = "customers_with_clusters.csv"
    df.to_csv(out_name, index=False)
    print(f"\nSaved results to {out_name}")

if __name__ == '{__main__':
    main()