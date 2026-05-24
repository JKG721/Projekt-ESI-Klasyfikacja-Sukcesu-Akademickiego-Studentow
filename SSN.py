import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Importujemy naszą własną funkcję z pliku dane.py
from dane import przygotuj_dane

# Wyciągamy tylko te zmienne, które są potrzebne dla Sieci Neuronowych
X, y, X_train_scaled, X_test_scaled, y_train, y_test, _, _ = przygotuj_dane()

# DEFINICJE KLAS SIECI NEURONOWYCH

class ProstaSiecNeuronowa:
    def __init__(self, input_size, hidden_size, output_size=1, learning_rate=0.01):
        self.lr = learning_rate
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def relu(self, z): return np.maximum(0, z)
    def relu_deriv(self, z): return (z > 0).astype(float)
    def sigmoid(self, z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)
        return self.A2

    def backward(self, X, Y):
        m = X.shape[0]
        dZ2 = self.A2 - Y
        dW2 = (1/m) * np.dot(self.A1.T, dZ2)
        db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_deriv(self.Z1)
        dW1 = (1/m) * np.dot(X.T, dZ1)
        db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X, Y, epochs):
        for i in range(epochs):
            self.forward(X)
            self.backward(X, Y)

    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)


class ZaawansowanaSiec(ProstaSiecNeuronowa):
    def __init__(self, input_size, hidden_size, activation='relu', learning_rate=0.1):
        super().__init__(input_size, hidden_size, 1, learning_rate)
        self.activation = activation

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        if self.activation == 'relu': self.A1 = np.maximum(0, self.Z1)
        elif self.activation == 'sigmoid': self.A1 = self.sigmoid(self.Z1)
        elif self.activation == 'tanh': self.A1 = np.tanh(self.Z1)
        elif self.activation == 'leaky_relu': self.A1 = np.where(self.Z1 > 0, self.Z1, 0.01 * self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)
        return self.A2

    def backward(self, X, Y):
        m = X.shape[0]
        dZ2 = self.A2 - Y
        dW2 = (1/m) * np.dot(self.A1.T, dZ2)
        db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        dA1 = np.dot(dZ2, self.W2.T)
        
        if self.activation == 'relu': dZ1 = dA1 * (self.Z1 > 0).astype(float)
        elif self.activation == 'sigmoid': dZ1 = dA1 * (self.A1 * (1 - self.A1))
        elif self.activation == 'tanh': dZ1 = dA1 * (1 - np.power(self.A1, 2))
        elif self.activation == 'leaky_relu': dZ1 = dA1 * np.where(self.Z1 > 0, 1, 0.01)
            
        dW1 = (1/m) * np.dot(X.T, dZ1)
        db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2


class OstatecznaSiecNeuronowa:
    def __init__(self, layer_sizes, learning_rate=0.1, weight_scale=0.01):
        self.num_layers = len(layer_sizes) - 1
        self.W = []
        self.b = []
        self.lr = learning_rate
        for i in range(self.num_layers):
            self.W.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * weight_scale)
            self.b.append(np.zeros((1, layer_sizes[i+1])))
            
    def relu(self, Z): return np.maximum(0, Z)
    def relu_deriv(self, Z): return (Z > 0).astype(float)
    def sigmoid(self, Z): return 1 / (1 + np.exp(-np.clip(Z, -500, 500)))

    def forward(self, X):
        self.A = [X]
        self.Z = []
        for i in range(self.num_layers - 1):
            Z_curr = np.dot(self.A[-1], self.W[i]) + self.b[i]
            self.Z.append(Z_curr)
            self.A.append(self.relu(Z_curr))
        Z_out = np.dot(self.A[-1], self.W[-1]) + self.b[-1]
        self.Z.append(Z_out)
        self.A.append(self.sigmoid(Z_out))
        return self.A[-1]

    def backward(self, X, Y):
        m = X.shape[0]
        dW = [None] * self.num_layers
        db = [None] * self.num_layers
        dZ = self.A[-1] - Y
        dW[-1] = (1/m) * np.dot(self.A[-2].T, dZ)
        db[-1] = (1/m) * np.sum(dZ, axis=0, keepdims=True)
        for i in range(self.num_layers - 2, -1, -1):
            dA = np.dot(dZ, self.W[i+1].T)
            dZ = dA * self.relu_deriv(self.Z[i])
            dW[i] = (1/m) * np.dot(self.A[i].T, dZ)
            db[i] = (1/m) * np.sum(dZ, axis=0, keepdims=True)
        for i in range(self.num_layers):
            self.W[i] -= self.lr * dW[i]
            self.b[i] -= self.lr * db[i]

    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)

    def train(self, X, Y, epochs, batch_size=None):
        m = X.shape[0]
        for _ in range(epochs):
            if batch_size is None or batch_size >= m:
                self.forward(X)
                self.backward(X, Y)
            else:
                indices = np.arange(m)
                np.random.shuffle(indices)
                for i in range(0, m, batch_size):
                    batch_idx = indices[i:i+batch_size]
                    X_batch = X[batch_idx]
                    Y_batch = Y[batch_idx]
                    self.forward(X_batch)
                    self.backward(X_batch, Y_batch)


# PĘTLE TESTUJĄCE PARAMETRY

# BADANIE PARAMETRU 1: Liczba neuronów w warstwie ukrytej
wartosci_neuronow = [4, 8, 16, 32] 
liczba_powtorzen = 3 
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu liczby neuronów ---")
for hidden_size in wartosci_neuronow:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = ProstaSiecNeuronowa(input_size=36, hidden_size=hidden_size, learning_rate=0.1)
        siec.train(X_train_scaled, y_train, epochs=1000)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    print(f"\nParametr: {hidden_size} neuronów ukrytych")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")
    print(f"-> Najlepszy wynik (Próba testowa):   {np.max(wyniki_test) * 100:.2f}%")

# BADANIE PARAMETRU 2: Współczynnik uczenia (Learning Rate)
wartosci_lr = [0.01, 0.05, 0.1, 0.5] 
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu współczynnika uczenia (Learning Rate) ---")
for lr in wartosci_lr:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = ProstaSiecNeuronowa(input_size=36, hidden_size=8, learning_rate=lr)
        siec.train(X_train_scaled, y_train, epochs=1000)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    print(f"\nParametr: Learning Rate = {lr}")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")
    print(f"-> Najlepszy wynik (Próba testowa):   {np.max(wyniki_test) * 100:.2f}%")

# BADANIE PARAMETRU 3: Liczba epok (iteracji uczenia)
wartosci_epok = [100, 500, 1000, 2000] 
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu liczby epok (Epochs) ---")
for epoki in wartosci_epok:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = ProstaSiecNeuronowa(input_size=36, hidden_size=8, learning_rate=0.1)
        siec.train(X_train_scaled, y_train, epochs=epoki)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    print(f"\nParametr: Liczba epok = {epoki}")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")
    print(f"-> Najlepszy wynik (Próba testowa):   {np.max(wyniki_test) * 100:.2f}%")

# BADANIE PARAMETRU 4: Wielkość próby testowej (Podział danych)
wartosci_podzialu = [0.1, 0.2, 0.3, 0.5] 
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu wielkości próby testowej ---")
for test_size in wartosci_podzialu:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=None) 
        y_tr = np.array(y_tr).reshape(-1, 1)
        y_te = np.array(y_te).reshape(-1, 1)
        scaler_temp = StandardScaler()
        X_tr_scaled = scaler_temp.fit_transform(X_tr)
        X_te_scaled = scaler_temp.transform(X_te)
        siec = ProstaSiecNeuronowa(input_size=36, hidden_size=8, learning_rate=0.1)
        siec.train(X_tr_scaled, y_tr, epochs=1000)
        wyniki_train.append(np.mean(siec.predict(X_tr_scaled) == y_tr))
        wyniki_test.append(np.mean(siec.predict(X_te_scaled) == y_te))
    print(f"\nParametr: Próba testowa = {test_size*100}% (Ucząca = {(1-test_size)*100}%)")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")
    print(f"-> Najlepszy wynik (Próba testowa):   {np.max(wyniki_test) * 100:.2f}%")

# BADANIE PARAMETRU 5: Funkcja aktywacji w warstwie ukrytej
wartosci_aktywacji = ['relu', 'sigmoid', 'tanh', 'leaky_relu']
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu funkcji aktywacji ---")
for akt in wartosci_aktywacji:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = ZaawansowanaSiec(input_size=36, hidden_size=8, activation=akt, learning_rate=0.1)
        siec.train(X_train_scaled, y_train, epochs=1000)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    print(f"\nParametr: Funkcja aktywacji = {akt}")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")
    print(f"-> Najlepszy wynik (Próba testowa):   {np.max(wyniki_test) * 100:.2f}%")

# --- BADANIE PARAMETRU 6: Liczba warstw ukrytych (Głębokość sieci) ---
architektury = [ [36, 1], [36, 8, 1], [36, 8, 4, 1], [36, 8, 8, 4, 1] ]
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu liczby warstw ukrytych ---")
for arch in architektury:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = OstatecznaSiecNeuronowa(layer_sizes=arch, learning_rate=0.1)
        siec.train(X_train_scaled, y_train, epochs=1000)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    print(f"\nParametr: Architektura sieci = {arch}")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")

# BADANIE PARAMETRU 7: Metoda uczenia (Rozmiar paczki danych - Batch Size)
wartosci_batch = [32, 128, 512, None]
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu metody uczenia (Rozmiar Batcha) ---")
for batch in wartosci_batch:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = OstatecznaSiecNeuronowa(layer_sizes=[36, 8, 1], learning_rate=0.05)
        siec.train(X_train_scaled, y_train, epochs=200, batch_size=batch)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    nazwa_batcha = "Cały zbiór (Full-Batch)" if batch is None else str(batch)
    print(f"\nParametr: Rozmiar paczki = {nazwa_batcha}")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")

# BADANIE PARAMETRU 8: Skala inicjalizacji początkowych wag
wartosci_wagi = [0.001, 0.01, 0.1, 1.0]
print("\n" + "="*50)
print("--- Rozpoczęcie analizy wpływu początkowych wag ---")
for skala in wartosci_wagi:
    wyniki_train, wyniki_test = [], []
    for _ in range(liczba_powtorzen):
        siec = OstatecznaSiecNeuronowa(layer_sizes=[36, 8, 1], learning_rate=0.1, weight_scale=skala)
        siec.train(X_train_scaled, y_train, epochs=1000)
        wyniki_train.append(np.mean(siec.predict(X_train_scaled) == y_train))
        wyniki_test.append(np.mean(siec.predict(X_test_scaled) == y_test))
    print(f"\nParametr: Skala mnożnika wag = {skala}")
    print(f"-> Średnia dokładność (Próba ucząca): {np.mean(wyniki_train) * 100:.2f}%")
    print(f"-> Średnia dokładność (Próba testowa): {np.mean(wyniki_test) * 100:.2f}%")