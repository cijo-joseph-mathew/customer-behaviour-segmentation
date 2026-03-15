# ===============================
# model.py
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# -------------------------------
# MAIN FUNCTION
# -------------------------------
def run_segmentation(csv_path):

    # 1️⃣ Load dataset
    df = pd.read_csv(csv_path)

    # 2️⃣ Handle missing values
    df.fillna("", inplace=True)

    # 3️⃣ Combine Voice of Customer text
    df["VOC_Text"] = (
        df["Browsing History"].astype(str) + " " +
        df["Product Reviews"].astype(str)
    )

    # 4️⃣ TF-IDF for VOC text
    tfidf = TfidfVectorizer(
        stop_words=stopwords.words('english'),
        max_features=100
    )
    text_features = tfidf.fit_transform(df["VOC_Text"]).toarray()

    # 5️⃣ Numerical features
    numeric_features = df[["Age", "Annual Income", "Time on Site"]]

    # 6️⃣ Scale numeric data
    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(numeric_features)

    # 7️⃣ Combine all features
    X = np.hstack((numeric_scaled, text_features))

    # ===============================
    # 🔹 ELBOW METHOD
    # ===============================
    wcss = []

    for k in range(1, 11):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)

    plt.figure()
    plt.plot(range(1, 11), wcss, marker='o')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("WCSS")
    plt.title("Elbow Method for Optimal k")
    plt.show()

    # ===============================
    # 🔹 SILHOUETTE SCORE
    # ===============================
    silhouette_scores = []

    for k in range(2, 11):  # silhouette needs at least 2 clusters
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        silhouette_scores.append(score)

    plt.figure()
    plt.plot(range(2, 11), silhouette_scores, marker='o')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score Analysis")
    plt.show()

    # ===============================
    # 🔹 FINAL MODEL (k = 3)
    # ===============================
    final_kmeans = KMeans(n_clusters=3, random_state=42)
    df["Cluster"] = final_kmeans.fit_predict(X)

    # 8️⃣ Marketing strategy mapping
    def marketing_strategy(cluster):
        if cluster == 0:
            return "Send personalized product recommendations"
        elif cluster == 1:
            return "Send discounts and cashback offers"
        else:
            return "Offer premium membership and exclusive deals"

    df["Marketing_Strategy"] = df["Cluster"].apply(marketing_strategy)

    return df
