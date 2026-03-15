# ================================
# app.py
# ================================

from model import run_segmentation
import matplotlib.pyplot as plt
import seaborn as sns

# Run the ML model
df = run_segmentation("ecommerce_behaviour.csv")

# Print output
print("\nCustomer Segmentation Output:\n")
print(df[['Customer ID', 'Cluster', 'Marketing_Strategy']])

# Visualization
sns.scatterplot(
    x=df['Annual Income'],
    y=df['Time on Site'],
    hue=df['Cluster'],
    palette='Set2'
)

plt.title("Customer Segmentation using VoC")
plt.xlabel("Annual Income")
plt.ylabel("Time on Site")
plt.show()
