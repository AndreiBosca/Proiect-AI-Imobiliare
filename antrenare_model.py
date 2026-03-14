import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


print(">>> Incepem procesarea datelor...")


try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("EROARE CRITICA: Nu gasesc fisierul 'train.csv'. Verifica calea fisierului!")
    exit()


features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']
target = 'SalePrice' 


data = df[features + [target]].dropna()


X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, 'scaler.pkl') 


plt.figure(figsize=(10, 6))
sns.scatterplot(x=data['GrLivArea'], y=data['SalePrice'], alpha=0.6)
plt.title('Corelatie: Pret vs Suprafata Locuibila')
plt.xlabel('Suprafata (sq ft)')
plt.ylabel('Pret ($)')
plt.savefig('grafic_analiza.png') 
print(">>> Graficul a fost salvat ca 'grafic_analiza.png'.")


print(">>> Antrenam modelele (proces intensiv de calcul)...")


lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)


model_nn = Sequential([
    
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    
    
    Dense(32, activation='relu'),
    
    
    Dense(1)
])


model_nn.compile(optimizer='adam', loss='mse')


model_nn.fit(X_train_scaled, y_train, epochs=100, batch_size=32, verbose=0)


joblib.dump(lin_reg, 'model_liniar.pkl')
model_nn.save('model_nn.keras') 


def arata_rezultate(nume, y_real, y_pred):
    """
    Functie auxiliara pentru calcularea si afisarea metricilor de performanta.
    y_real: Preturile adevarate din setul de test
    y_pred: Preturile estimate de model
    """
    
    rmse = np.sqrt(mean_squared_error(y_real, y_pred))
    
    
    r2 = r2_score(y_real, y_pred)
    
    print(f"\nRezultate {nume}:")
    print(f"  RMSE (Eroare medie): ${rmse:,.0f}")
    print(f"  R2 Score (Acuratete): {r2:.4f}")

print("\n--- REZULTATE FINALE SI COMPARATIE ---")


preds_linear = lin_reg.predict(X_test_scaled)
arata_rezultate("Regresie Liniara", y_test, preds_linear)


preds_nn = model_nn.predict(X_test_scaled).flatten()
arata_rezultate("Retea Neuronala", y_test, preds_nn)