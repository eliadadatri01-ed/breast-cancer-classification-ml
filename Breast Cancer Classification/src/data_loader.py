import pandas as pd

def load_data(csv_path: str):
    df = pd.read_csv(csv_path)

    X = df.drop("diagnosis", axis=1)  
    y = df["diagnosis"]

    return X, y

#in questo file carichiamo i dati(file csv)