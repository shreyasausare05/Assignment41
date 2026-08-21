from xml.parsers.expat import errors

from matplotlib import axis
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix



def LoadData(FileName):
    df = pd.read_csv(FileName)

    print("Data Load Succesfully")
    print(df.head())

    return df

def processdata(df):
    
    print("Clean the Dataset")
    

    df.dropna(inplace=True)

    print("Shape of dataset :",df.shape)
    print("Toatl records :",df.shape[0])
    print("Toatl columns ;",df.shape[1])
    return df

def drop(df):

    df = df.drop([
        "Malic acid",
        "Total phenols",
        "Nonflavanoid phenols",
        "Proanthocyanins",
        "Hue",

    ],axis = 1,inplace =False,errors ="ignore"
    )
    return df

def splitdata(df):

    X = df.drop("Class",axis =1)
    Y = df["Class"]

    X_train, X_test ,Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size= 0.2,
        random_state= 42,
        stratify=Y

    )
    return X_train,X_test,Y_train,Y_test



def trainModel(X_train,Y_train):
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    #X_test = scaler.fit_transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model =model.fit(X_train,Y_train)

    print("Model trained succesfully")

    return model,scaler

def testModel(model,scaler,X_test,Y_test):
    X_test = scaler.transform(X_test)
    Y_pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test,Y_pred)
    print("Accuracy is ;",accuracy*100)
    print(confusion_matrix(Y_test,Y_pred))

    return accuracy


def main():
    filename ="WinePredictor.csv"
    df =LoadData(filename)
    df=processdata(df)
    df = drop(df)
    X_train,X_test, Y_train,Y_test =splitdata(df)
    model,scaler =trainModel(X_train,Y_train)
    testModel(model,scaler,X_test,Y_test)

   

if __name__ == "__main__":
    main()