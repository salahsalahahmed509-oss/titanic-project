import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
df = pd.read_csv(r"C:\Users\20100\Desktop\titanic-project\taitank.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
Survival_rate=df.groupby("Sex")["Survived"].mean()
print("the Survival_rate ",Survival_rate)
Survival_of_Pclass=df.groupby("Pclass")["Survived"].mean().sort_values(ascending=False)
print("the Survived of Pclass:",Survival_of_Pclass)
Survival_of_Parch=df.groupby("Parch")["Survived"].mean()
print("the Survived of Parch",Survival_of_Parch)
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 40, 60, 100],
    labels=["Child", "Teen", "Adult", "Mid Age", "Old"]
)

result = df.groupby(["Sex", "Pclass"])["Survived"].mean()
print(result)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

sns.barplot(x="Sex", y="Survived",color="green" ,data=df, ax=axes[0,0])
axes[0,0].set_title("By Gender")

sns.barplot(x="Pclass", y="Survived",color="red" ,data=df, ax=axes[0,1])
axes[0,1].set_title("By Class")

sns.barplot(x="Parch", y="Survived",color="orange" ,data=df, ax=axes[1,0])
axes[1,0].set_title("By Parch",fontsize=10)
sns.barplot(x="Age_Group", y="Survived", color="blue", data=df, ax=axes[1,1])

axes[1,1].set_title("By Age Group",fontsize=12)
plt.tight_layout()
plt.show()
