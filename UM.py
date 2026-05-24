from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Importujemy naszą własną funkcję z pliku dane.py
from dane import przygotuj_dane

# Wyciągamy tylko te zmienne, które są potrzebne dla Uczenia Maszynowego (z ignorowaniem formatu SSN)
_, _, X_train_scaled, X_test_scaled, _, _, y_train_ml, y_test_ml = przygotuj_dane()

# TESTOWANIE 4 METOD UCZENIA MASZYNOWEGO

# METODA 1: K-Najbliższych Sąsiadów (k-NN)
# Parametr: Liczba sąsiadów
wartosci_knn = [3, 5, 7, 9]

print("\n" + "="*50)
print("--- 1. K-Najbliższych Sąsiadów (k-NN) ---")
for k in wartosci_knn:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train_ml)
    
    acc_train = accuracy_score(y_train_ml, model.predict(X_train_scaled)) * 100
    acc_test = accuracy_score(y_test_ml, model.predict(X_test_scaled)) * 100
    
    print(f"Parametr: {k} sąsiadów | Train: {acc_train:.2f}% | Test: {acc_test:.2f}%")


# METODA 2: Drzewo decyzyjne
# Parametr: Maksymalna głębokość drzewa (None oznacza brak limitu)
wartosci_drzewo = [3, 5, 10, None]

print("\n" + "="*50)
print("--- 2. Drzewo decyzyjne (Decision Tree) ---")
for depth in wartosci_drzewo:
    # random_state=42 zapewnia powtarzalność wyników
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train_scaled, y_train_ml)
    
    acc_train = accuracy_score(y_train_ml, model.predict(X_train_scaled)) * 100
    acc_test = accuracy_score(y_test_ml, model.predict(X_test_scaled)) * 100
    
    nazwa_depth = "Brak limitu" if depth is None else depth
    print(f"Parametr: Głębokość {nazwa_depth} | Train: {acc_train:.2f}% | Test: {acc_test:.2f}%")


# METODA 3: Las losowy (Random Forest)
# Parametr: Liczba drzew w lesie
wartosci_las = [10, 50, 100, 200]

print("\n" + "="*50)
print("--- 3. Las losowy (Random Forest) ---")
for estimators in wartosci_las:
    model = RandomForestClassifier(n_estimators=estimators, random_state=42)
    model.fit(X_train_scaled, y_train_ml)
    
    acc_train = accuracy_score(y_train_ml, model.predict(X_train_scaled)) * 100
    acc_test = accuracy_score(y_test_ml, model.predict(X_test_scaled)) * 100
    
    print(f"Parametr: {estimators} drzew | Train: {acc_train:.2f}% | Test: {acc_test:.2f}%")


# METODA 4: Maszyna Wektorów Nośnych (SVM)
# Parametr: Rodzaj jądra (Kernel)
wartosci_svm = ['linear', 'poly', 'rbf', 'sigmoid']

print("\n" + "="*50)
print("--- 4. Maszyna Wektorów Nośnych (SVM) ---")
for jądro in wartosci_svm:
    model = SVC(kernel=jądro, random_state=42)
    model.fit(X_train_scaled, y_train_ml)
    
    acc_train = accuracy_score(y_train_ml, model.predict(X_train_scaled)) * 100
    acc_test = accuracy_score(y_test_ml, model.predict(X_test_scaled)) * 100
    
    print(f"Parametr: Jądro '{jądro}' | Train: {acc_train:.2f}% | Test: {acc_test:.2f}%")