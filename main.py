import os
import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline


MODEL_FILE='model.pkl'
PIPELINE_FILE='pipeline.pkl'

if not os.path.exists(MODEL_FILE):
    def make_pipeline():
        pipeline=Pipeline([
        ("imputer",SimpleImputer(strategy="median"))
    ])
        return pipeline
    # Load the dataset
    df=pd.read_csv("data.txt",sep=';',low_memory=False)
    df.replace("?",np.nan,inplace=True)

    #Converting Columns Datatype to float
    numeric_col=df.columns[2:]
    df[numeric_col]=df[numeric_col].apply(
        pd.to_numeric,
        errors='coerce'
    )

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

    #Train Test Split
    X_train,X_test,y_train,y_test=train_test_split(features,label,test_size=0.2,random_state=42)
    # Handling Missing Value
    pipeline=make_pipeline()
    X_train = pipeline.fit_transform(X_train)
    X_test = pipeline.transform(X_test)

    #Random Forest Model
    model=RandomForestRegressor(random_state=42)
    model.fit(X_train,y_train)
    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    print("Model Trained Succesfully")

else:
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELINE_FILE)
    # Example new data
    new_data = pd.DataFrame([{
        "Global_active_power": 4.216,
        "Voltage": 234.840,
        "Global_intensity": 18.400,
        "Sub_metering_1": 0.000,
        "Sub_metering_2": 1.000,
        "Sub_metering_3": 17.000,
        "Hour": 17,
        "Day": 16,
        "Month": 12
    }])

    # Apply preprocessing
    new_data = pipeline.transform(new_data)

    # Prediction
    prediction = model.predict(new_data)

    print("Predicted Global Reactive Power:", prediction[0])
