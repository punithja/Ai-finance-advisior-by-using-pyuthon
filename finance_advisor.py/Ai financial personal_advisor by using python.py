import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# ---------------------------
# Helper: Safe Input Function
# ---------------------------
def get_float_input(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("❌ Invalid input. Please enter a number.")

# ---------------------------
# Step 0: Past 12 Months Data
# ---------------------------
past_data = {
    "Month": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
    "Rent": [18000]*12,
    "Food": [10000,10500,11000,11500,12000,11800,12000,12200,12500,12000,11800,11900],
    "Travel": [7000,7200,7400,7600,7800,8000,8200,8000,7900,8100,8000,8050],
    "Shopping": [5000,5200,5400,5600,5800,6000,6200,6400,6600,6800,7000,7200],
    "Entertainment": [3000,3100,3200,3300,3400,3500,3600,3700,3800,3900,4000,4100],
    "Other": [2000,2100,2200,2300,2400,2500,2600,2700,2800,2900,3000,3100]
}

df_past = pd.DataFrame(past_data)
categories = ["Rent","Food","Travel","Shopping","Entertainment","Other"]

# ---------------------------
# Step 1: User Input
# ---------------------------
income = get_float_input("Enter your current monthly income: ₹")

current_expenses = {}
for cat in categories:
    current_expenses[cat] = get_float_input(f"Enter current month expense for {cat}: ₹")

savings_goal = get_float_input("Enter your monthly savings goal (₹): ")

df_current = pd.DataFrame(list(current_expenses.items()), columns=["Category", "Amount"])

# ---------------------------
# Step 2: Overspending Alerts
# ---------------------------
avg_expense = df_current["Amount"].mean()
overspending = df_current[df_current["Amount"] > avg_expense]

print("\n📊 Personal Finance Report 📊")
print(f"Monthly Income: ₹{income}")
print("\nCurrent Month Expenses:")
print(df_current)

print("\n⚠️ Overspending Alert:")
if overspending.empty:
    print("✅ No overspending detected. Great job!")
else:
    for _, row in overspending.iterrows():
        percent = (row["Amount"] / income) * 100
        print(f"- You are spending {percent:.2f}% of income on {row['Category']}")

# ---------------------------
# Step 3: Recommendations
# ---------------------------
total_expense = df_current["Amount"].sum()
required_savings = savings_goal - (income - total_expense)

print(f"\nTotal Expenses: ₹{total_expense:.2f}")
print(f"Remaining after expenses: ₹{income - total_expense:.2f}")

print("\n💡 Suggestions to Meet Your Savings Goal:")
if required_savings <= 0:
    print(f"✅ You can save ₹{income - total_expense:.2f} this month — meets your goal of ₹{savings_goal}")
else:
    print(f"⚠️ You need to reduce ₹{required_savings:.2f} to meet your savings goal.")

# Adjust spending
total_overspending = overspending["Amount"].sum() if not overspending.empty else 1  # avoid div by 0

recommended = []
print("\n🔹 Recommended Adjusted Spending per Category:")
for _, row in df_current.iterrows():
    if row["Amount"] > avg_expense:
        reduction = (row["Amount"] / total_overspending) * required_savings
        adjusted_amount = row["Amount"] - reduction if required_savings > 0 else row["Amount"]
    else:
        adjusted_amount = row["Amount"]
    recommended.append(adjusted_amount)
    print(f"- {row['Category']}: ₹{adjusted_amount:.2f}")

# ---------------------------
# Step 4: Predict Next Month
# ---------------------------
predicted_expenses = {}
print("\n📈 Predicted Next Month Expenses:")
for cat in categories:
    model = LinearRegression()
    X = np.arange(1, 13).reshape(-1, 1)
    y = df_past[cat].values
    model.fit(X, y)
    prediction = model.predict(np.array([[13]]))[0]
    predicted_expenses[cat] = prediction
    print(f"- {cat}: ₹{prediction:.2f}")

# ---------------------------
# Step 5: Pie Chart
# ---------------------------
plt.figure(figsize=(6,6))
plt.pie(df_current["Amount"], labels=df_current["Category"], autopct="%1.1f%%", startangle=90)
plt.title("Current Month Expense Distribution")
plt.savefig("expense_pie_chart.png")
plt.close()
print("\n✅ Pie chart saved as 'expense_pie_chart.png'")

# ---------------------------
# Step 6: Comparison Bar Chart
# ---------------------------
current = df_current["Amount"].tolist()
predicted = [predicted_expenses[cat] for cat in categories]

x = np.arange(len(categories))
width = 0.25

plt.figure(figsize=(10,6))
plt.bar(x - width, current, width, label='Current', color='skyblue')
plt.bar(x, recommended, width, label='Recommended', color='lightgreen')
plt.bar(x + width, predicted, width, label='Predicted', color='orange')

plt.xlabel('Category')
plt.ylabel('Amount (₹)')
plt.title('Expense Comparison: Current vs Recommended vs Predicted')
plt.xticks(x, categories)
plt.legend()

# Add value labels
for i in range(len(categories)):
    plt.text(x[i]-width, current[i]+100, f'{current[i]:.0f}', ha='center', fontsize=8)
    plt.text(x[i], recommended[i]+100, f'{recommended[i]:.0f}', ha='center', fontsize=8)
    plt.text(x[i]+width, predicted[i]+100, f'{predicted[i]:.0f}', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig("expense_comparison_chart.png")
plt.close()
print("✅ Comparison chart saved as 'expense_comparison_chart.png'")
