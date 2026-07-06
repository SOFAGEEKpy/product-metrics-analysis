"""
Продуктовая аналитика на данных Telco Customer Churn
Датасет: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv('WA_Fn-UseCases_Telco-Customer-Churn.csv')

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print(f"Всего клиентов: {len(df)}")
print(f"Доля оттока: {df['Churn'].mean():.2%}")

#  Динамика (сколько месяцев клиент с нами)
plt.figure(figsize=(10, 5))
df['tenure'].hist(bins=30, edgecolor='black')
plt.title('Распределение клиентов по сроку обслуживания (tenure)')
plt.xlabel('Месяцев с нами')
plt.ylabel('Количество клиентов')
plt.axvline(df['tenure'].median(), color='red', linestyle='--', label=f"Медиана: {df['tenure'].median()}")
plt.legend()
plt.tight_layout()
plt.savefig('tenure_distribution.png', dpi=100)
plt.show()

#  Сегментация: отток по типам контракта
churn_by_contract = df.groupby('Contract')['Churn'].agg(['mean', 'count'])
churn_by_contract.columns = ['churn_rate', 'total']
churn_by_contract = churn_by_contract.sort_values('churn_rate', ascending=False)

print("\nОтток по типу контракта:")
print(churn_by_contract)

plt.figure(figsize=(8, 5))
sns.barplot(x=churn_by_contract.index, y=churn_by_contract['churn_rate'] * 100, palette='Reds_r')
plt.title('Доля оттока по типу контракта')
plt.ylabel('Churn rate, %')
plt.xlabel('Тип контракта')
plt.tight_layout()
plt.savefig('churn_by_contract.png', dpi=100)
plt.show()


#  Воронка: Интернет-сервисы → Доп. услуги → Отток
funnel = pd.DataFrame({
    'step': [
        'Всего клиентов',
        'Есть интернет-сервис',
        'Подключено ≥2 доп. услуг (StreamingTV/Movies, Security...)',
        'Из них ушли (Churn=1)'
    ],
    'count': [
        len(df),
        (df['InternetService'] != 'No').sum(),
        ((df['StreamingTV'] == 'Yes') | (df['StreamingMovies'] == 'Yes') | 
         (df['OnlineSecurity'] == 'Yes') | (df['TechSupport'] == 'Yes')).sum(),
        df[
            ((df['StreamingTV'] == 'Yes') | (df['StreamingMovies'] == 'Yes') | 
             (df['OnlineSecurity'] == 'Yes') | (df['TechSupport'] == 'Yes'))
            & (df['Churn'] == 1)
        ].shape[0]
    ]
})
funnel['conversion'] = funnel['count'] / funnel['count'].iloc[0] * 100

print("\nВоронка:")
print(funnel)

# 5. A/B-тест : влияет ли PaperlessBilling на отток?
# Гипотеза: клиенты с paperless billing уходят реже
group_a = df[df['PaperlessBilling'] == 'Yes']['Churn']   # Paperless
group_b = df[df['PaperlessBilling'] == 'No']['Churn']    # Paper

conv_a = group_a.mean()
conv_b = group_b.mean()

# Z-test для двух пропорций
z_stat, p_value = stats.proportions_ztest(
    count=[group_a.sum(), group_b.sum()],
    nobs=[len(group_a), len(group_b)]
)

print("\n=== A/B-тест: PaperlessBilling vs Churn ===")
print(f"Группа A (Paperless): n={len(group_a)}, churn rate={conv_a:.2%}")
print(f"Группа B (Paper):     n={len(group_b)}, churn rate={conv_b:.2%}")
print(f"Разница: {(conv_b - conv_a):.2%} п.п.")
print(f"Z-статистика: {z_stat:.3f}, p-value: {p_value:.4f}")
print(f"Вывод: разница {'статистически значима' if p_value < 0.05 else 'НЕ значима'} (α=0.05)")