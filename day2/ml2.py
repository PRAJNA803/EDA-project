import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import os

# category_encoders is needed for target encoding
try:
    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder = None
    print("Warning: category_encoders is not installed. Target Encoding will be skipped.")

def main():
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trains.csv")

    if not os.path.exists(file_path):
        print("Error: trains.csv not found!")
        return

    df = pd.read_csv(file_path)
    print(df.columns.tolist())

    print(f"Loading dataset successfully.Rows:{df.shape[0]},features:{df.shape[1]}\n")
    #handling missing values
    print("handling missing data")
    print("Artificially creating some 'Hits' (H) data to demonstrate filling")

    df.loc[0:25,'H']=np.nan
    imputer=SimpleImputer(strategy='median')
    df[['H']]=imputer.fit_transform(df[['H']])
    print(f"imputation complete .'Hits'(H) now has {df['H'].isnull().sum()} missing values")

    print("Evaluating the skewness of the Runs(R) distribution...")
    df['LogRuns']=np.log1p(df['R'])
    print(f"Log Trasformation applied.Newshewness:{df['LogRuns'].skew():.2f}closer to 0 is perfectly balanced \n")

    #HIght Cardinality

    #Creating High Cardinality Manually

    df['Team_ID']=['Team_'+str(np.random.randint(1,150))for _ in range(len(df))]

    if TargetEncoder is not None:
        print("Applying TArget Encoder")

        encoder=TargetEncoder()

        df['Team_ID_Encoded']=encoder.fit_transform(df['Team_ID'],df['W'])
    
    else:
        print("category encoder not installed")

    
    feature_to_test = ['R', 'HR', 'BB', 'H']

    x_features=df[feature_to_test].fillna(0)
    y_target=df['W']

    selector=SelectKBest(score_func=mutual_info_regression,k=2)


    selector.fit(x_features, y_target)
    winning_features=selector.get_support()
    best_features=x_features.columns[winning_features].tolist()

    print("Best Features:", best_features)

    #splitting data

    x=df[best_features]
    y=df["W"]

    X_train,X_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

    print(f"Training Data Size:{X_train.shape}")
    print(f"Testing Data Size:{X_test.shape}\n")

    #Training Model

    model=LinearRegression()
    model.fit(X_train,y_train)

    prediction=model.predict(X_test)
    print(prediction) 

    actual_wins=y_test.head(3).values
    predicted_wins=prediction[:3]

    for i in range(3):
        predicted=round(predicted_wins[i])
        actual=actual_wins[i]
        difference=abs(actual-predicted)

        print(f"Mosel guessed:{predicted}")   
        print(f"actual Answer:{actual}\n")
        print(f"difference:{difference}")

if __name__ == '__main__':
    main()  