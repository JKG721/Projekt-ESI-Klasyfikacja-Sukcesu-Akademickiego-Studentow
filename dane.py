import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def przygotuj_dane():
    # 1. Wczytanie i czyszczenie
    df = pd.read_csv('students_dropout_academic_success.csv')
    df = df[df['target'] != 'Enrolled'].copy()
    df['target'] = df['target'].map({'Dropout': 0, 'Graduate': 1})

    X = df.drop('target', axis=1)
    y = df['target']

    # 2. Podział 80/20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Standaryzacja
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Formaty etykiet dla różnych metod
    y_train_ssn = np.array(y_train).reshape(-1, 1)  # 2D dla Sieci Neuronowych
    y_test_ssn = np.array(y_test).reshape(-1, 1)
    
    y_train_ml = np.array(y_train).ravel()          # 1D dla Uczenia Maszynowego
    y_test_ml = np.array(y_test).ravel()

    return X, y, X_train_scaled, X_test_scaled, y_train_ssn, y_test_ssn, y_train_ml, y_test_ml