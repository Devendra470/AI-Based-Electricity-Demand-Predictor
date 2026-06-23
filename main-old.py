import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import root_mean_squared_error

# Load the dataset
df=pd.read_csv("data.txt",sep=';',low_memory=False)
df.replace("?",np.nan,inplace=True)

#Converting Columns Datatype to float
numeric_col=df.columns[2:]
df[numeric_col]=df[numeric_col].astype(float)

#Combining Date and Time Column and extracting Hour Day and Month Seperately
df['DateTime']=pd.to_datetime(df['Date']+' '+df['Time'],dayfirst=True)
df['Hour']=df['DateTime'].dt.hour
df['Day']=df['DateTime'].dt.day
df['Month']=df['DateTime'].dt.month
df=df.drop(["Date","Time","DateTime"],axis=1)

df=df.dropna(subset=["Global_reactive_power"])

# Extracting Features and Labels
label=df["Global_reactive_power"].copy()
features=df.drop("Global_reactive_power",axis=1).copy()

# Handling Missing Value
imputer=SimpleImputer(strategy="median")
features=imputer.fit_transform(features)
#Train Test Split
X_train,X_test,y_train,y_test=train_test_split(features,label,test_size=0.2,random_state=42)

#Linear Regression Model
reg=LinearRegression()
reg.fit(X_train,y_train)
linear_predict=reg.predict(X_test)
linear_rmses=-cross_val_score(reg,features,label,cv=10,scoring="neg_root_mean_squared_error")
print("-------------Linear Regression RMSE-------------\n")
print(pd.Series(linear_rmses).describe())

#Decision Tree Model
tree=DecisionTreeRegressor(random_state=42)
tree.fit(X_train,y_train)
tree_preds=tree.predict(X_test)
tree_rmses=-cross_val_score(tree,features,label,scoring="neg_root_mean_squared_error",cv=10)
print("-------------Decision Tree RMSE-------------\n")
print(pd.Series(tree_rmses).describe())

#Random Forest Model
forest=RandomForestRegressor(random_state=42)
forest.fit(X_train,y_train)
forest_preds=forest.predict(X_test)
forest_rmses=-cross_val_score(forest,features,label,scoring="neg_root_mean_squared_error",cv=10)
print("-------------Random Forest RMSE-------------\n")
print(pd.Series(forest_rmses).describe())