
import pandas as pd
import mysql.connector

#Step 1 — Get the data from MySQL

connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="YOUR_PASSWORD",
    database="tourism_data"
)

query = """

SELECT
    Booking_Date,
    Sales_Amount
FROM tourism_sales
"""

df = pd.read_sql(query, connection)

connection.close()

print(df.head())

#Step 2 — Convert the date

df['Booking_Date'] = pd.to_datetime(df['Booking_Date'],format = "%d-%m-%Y")
print(df.dtypes)


#Step 3 — Create monthly sales

monthly_sales = (
    df.set_index('Booking_Date')
    .resample('ME')['Sales_Amount']
    .sum()
    .reset_index()
    )
print(monthly_sales)


#Step 4 — Check your historical sales

print(monthly_sales.describe())


#Step 5 — Find yearly sales in Python

yearly_sales = (
    df.set_index('Booking_Date')
    .resample('YE')['Sales_Amount']
    .sum()
    .reset_index()
    )
print(yearly_sales)

#Step 6 — Calculate Year-over-Year growth

yearly_sales['YoY_Growth'] = (
    yearly_sales['Sales_Amount'].pct_change()*100
    )
print(yearly_sales)


#Step 7 — Plot yearly sales

import matplotlib.pyplot as plt
plt.figure(figsize=(10,5))
plt.plot(
    yearly_sales['Booking_Date'],
    yearly_sales['Sales_Amount'],
    marker='o'
)
plt.title("Yearly_Tourism_Sales")
plt.xlabel('Year')
plt.ylabel('Sales Amount')
plt.grid(True)
plt.xticks(rotation = 45)
plt.show()



##Step 8 — Prepare data for forecasting

forecast_data = monthly_sales.copy()
forecast_data = forecast_data.rename(
    columns={
        'Booking_Date' : 'ds',
        'Sales_Amount' : 'y'
        }
    )
print(forecast_data)

#Create the forecasting model

from prophet import Prophet
model=Prophet()
model.fit(forecast_data)


# Create future dates

future = model.make_future_dataframe(
    periods = 60,
    freq="ME"
    )
print(future.tail())



#Predict Future Sales

forecast=model.predict(future)
print(
    forecast[
        ['ds','yhat','yhat_lower','yhat_upper']
        ].tail(60)
    )
#Visualize the Forecast
fig=model.plot(forecast)
plt.title("Tourism Sales Forecast ")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.show()


#Step 14 — Check trend and seasonality

fig = model.plot_components(forecast)
plt.show()

#Step 15 — Get only future predictions

future_forecast = forecast[
    forecast['ds'] > monthly_sales['Booking_Date'].max()
]

print(
    future_forecast[
        ['ds', 'yhat', 'yhat_lower', 'yhat_upper']
    ]
)


#Step 16 — Find yearly predicted sales

future_forecast = future_forecast.copy()

future_forecast['Year'] = (
    future_forecast['ds'].dt.year
)

yearly_forecast = (
    future_forecast
    .groupby('Year')['yhat']
    .sum()
    .reset_index()
)

print(yearly_forecast)

#Step 17 — Plot 5-year prediction
plt.figure(figsize=(10,5))
plt.plot(
    yearly_forecast['Year'],
    yearly_forecast['yhat'],
    marker='o'
)

plt.title('Tourism Sales Prediction for Next 5 Years')
plt.xlabel('Year')
plt.ylabel('Predicted Sales')
plt.grid(True)
plt.show()


# ============================================================
# STEP 18 — Save MONTHLY forecast
# ============================================================


monthly_forecast_for_powerbi = future_forecast[
    ['ds', 'Year', 'yhat', 'yhat_lower', 'yhat_upper']
].copy()

monthly_forecast_for_powerbi = monthly_forecast_for_powerbi.rename(
    columns={
        'ds': 'Date',
        'yhat': 'Forecast_Sales',
        'yhat_lower': 'Lower_Bound',
        'yhat_upper': 'Upper_Bound'
    }
)

monthly_forecast_for_powerbi.to_csv(
    'tourism_sales_forecast_monthly.csv',
    index=False
)

print("Monthly forecast saved successfully.")


# ============================================================
# STEP 19 — Save YEARLY forecast
# ============================================================

yearly_forecast.to_csv(
    'tourism_sales_forecast_yearly.csv',
    index=False
)

print("Yearly forecast saved successfully.")


# ============================================================
# STEP 20 — Final confirmation
# ============================================================

print("\n==============================================")
print("FORECAST FILES CREATED SUCCESSFULLY")
print("==============================================")

print("\nMonthly file:")
print(r'C:\Users\harsh\OneDrive\Desktop\only hars\python\tourism_sales_forecast_monthly.csv')

print("\nYearly file:")
print(r'C:\Users\harsh\OneDrive\Desktop\only hars\python\tourism_sales_forecast_yearly.csv')

print("\nYEARLY FORECAST:")
print(yearly_forecast)






