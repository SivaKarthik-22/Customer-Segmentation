import numpy as np
import pandas as pd

np.random.seed(42)

n_customers = 500

customer_id = np.arange(1, n_customers + 1)
age = np.random.randint(18, 71, size=n_customers)
gender = np.random.choice(['Female', 'Male', 'Non-binary'], size=n_customers, p=[0.48, 0.48, 0.04])
income = np.random.normal(65000, 18000, size=n_customers).clip(20000, 150000).round(0)

purchase_frequency = np.random.poisson(6, size=n_customers).clip(1, 25)
average_order_value = np.random.normal(75, 35, size=n_customers).clip(10, 300).round(2)
recency_days = np.random.exponential(scale=30, size=n_customers).clip(1, 120).round(0)

product_interest = np.random.choice(
    ['Electronics', 'Apparel', 'Home & Garden', 'Beauty', 'Sports'],
    size=n_customers,
    p=[0.22, 0.24, 0.20, 0.18, 0.16]
)

loyalty_tier = np.random.choice(['Bronze', 'Silver', 'Gold', 'Platinum'], size=n_customers, p=[0.4, 0.35, 0.2, 0.05])

customer_data = pd.DataFrame({
    'customer_id': customer_id,
    'age': age,
    'gender': gender,
    'income': income,
    'purchase_frequency': purchase_frequency,
    'average_order_value': average_order_value,
    'recency_days': recency_days,
    'product_interest': product_interest,
    'loyalty_tier': loyalty_tier,
})

customer_data['annual_spend'] = (customer_data['purchase_frequency'] * customer_data['average_order_value'] * 12).round(2)

customer_data.to_csv('data/customers.csv', index=False)
print('Generated data saved to data/customers.csv')
