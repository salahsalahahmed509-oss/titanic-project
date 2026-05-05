import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 

df = pd.read_csv(r"C:\Users\20100\Desktop\titanic-project\taitank.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

Survival_rate = df.groupby("Sex")["Survived"].mean()
print("the Survival_rate ",Survival_rate)

Survival_of_Pclass = df.groupby("Pclass")["Survived"].mean().sort_values(ascending=False)
print("the Survived of Pclass:",Survival_of_Pclass)

Survival_of_Parch = df.groupby("Parch")["Survived"].mean()
print("the Survived of Parch",Survival_of_Parch)

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 40, 60, 100],
    labels=["Child", "Teen", "Adult", "Mid Age", "Old"]
)

result = df.groupby(["Sex", "Pclass"])["Survived"].mean()
print(result)

# -------------------------
# 🔥 DASHBOARD UPGRADED ONLY
# -------------------------

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Titanic Survival Analysis Dashboard", fontsize=18, fontweight="bold")

# 1 - Gender
sns.barplot(x="Sex", y="Survived", data=df, ax=axes[0,0], palette="Set2")
axes[0,0].set_title("Survival by Gender")
axes[0,0].set_ylabel("Survival Rate")

# 2 - Class
sns.barplot(x="Pclass", y="Survived", data=df, ax=axes[0,1], palette="Blues")
axes[0,1].set_title("Survival by Passenger Class")
axes[0,1].set_ylabel("Survival Rate")

# 3 - Family
sns.barplot(x="Parch", y="Survived", data=df, ax=axes[1,0], palette="Oranges")
axes[1,0].set_title("Survival by Family Size (Parch)",fontsize=10)
axes[1,0].set_ylabel("Survival Rate")

# 4 - Age Group
sns.barplot(x="Age_Group", y="Survived", data=df, ax=axes[1,1], palette="Greens")
axes[1,1].set_title("Survival by Age Group",fontsize=10)
axes[1,1].set_ylabel("Survival Rate")

# layout fix
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()