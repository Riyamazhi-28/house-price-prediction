import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib 

data = pd.read_csv("house_data.csv")
# Seprating input and target feature
x = data[["Size", "Bedrooms","Age"]]
y = data["Price"]      

# Creating linear Regression Model
model = LinearRegression()
model.fit(x,y)

joblib.dump(model,"house_model.pkl")
print("Model Trained Successfully and saved as house_model.pkl")

