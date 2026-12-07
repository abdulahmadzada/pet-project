# Customer Churn Prediction

Бинарная классификация: предсказание оттока клиентов телеком-компании
на датасете IBM Telco Customer Churn.

## Что сделано
- EDA, очистка данных (TotalCharges, пропуски), кодирование признаков
- Сравнение Logistic Regression и Random Forest
- Метрики: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
- Анализ важности признаков
- Единый sklearn Pipeline, сохранение модели через Joblib

## Результаты
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8413 |
| Random Forest | 0.7658 | 0.5521 | 0.6230 | 0.5854 | 0.8218 |

(скопируйте из reports/metrics.csv)

## Ключевые выводы
- (напишите 2–3 вывода по feature_importance.png и EDA)

## Запуск
См. команды выше. Датасет: Kaggle "Telco Customer Churn" -> data/telco_churn.csv

## Стек
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib