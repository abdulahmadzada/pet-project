from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/telco_churn.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print(df.shape)
print(df.info())
print("Пропуски:\n", df.isna().sum()[df.isna().sum() > 0])
print("Баланс классов:\n", df["Churn"].value_counts(normalize=True))

sns.countplot(data=df, x="Churn")
plt.title("Распределение целевой переменной")
plt.savefig(FIG_DIR / "class_balance.png", bbox_inches="tight")
plt.close()

sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn по типу контракта")
plt.savefig(FIG_DIR / "churn_by_contract.png", bbox_inches="tight")
plt.close()

sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Срок обслуживания (мес.) и отток")
plt.savefig(FIG_DIR / "tenure_by_churn.png", bbox_inches="tight")
plt.close()

sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Месячный платёж и отток")
plt.savefig(FIG_DIR / "monthly_by_churn.png", bbox_inches="tight")
plt.close()

print("Графики сохранены в", FIG_DIR)