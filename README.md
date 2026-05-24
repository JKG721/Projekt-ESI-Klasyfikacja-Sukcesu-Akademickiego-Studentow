# Projekt ESI: Klasyfikacja Sukcesu Akademickiego Studentów

Projekt dotyczy przewidywania wyników studentów (klasyfikacja binarna: **Dropout** vs **Graduate**) na podstawie danych demograficznych i akademickich.

## Struktura Modułowa Projektu
* `dane.py` – Centralny moduł przetwarzania: czyszczenie danych (usunięcie klasy 'Enrolled'), kodowanie etykiet, podział 80/20 oraz standaryzacja (`StandardScaler`).
* `Projekt_SSN.py` – Autorska implementacja wielowarstwowej sieci neuronowej w `NumPy` (Forward/Backward propagation od podstaw).
* `Projekt_UM.py` – Implementacja klasycznych modeli uczenia maszynowego przy użyciu biblioteki `Scikit-Learn`.

---

## CZĘŚĆ 1: Sztuczne Sieci Neuronowe (SSN)
*Własna implementacja z analizą 8 parametrów.*

### 1. Liczba neuronów w warstwie ukrytej
| Neurony | Train Acc | Test Acc | Najlepszy wynik |
| :--- | :---: | :---: | :---: |
| 4 | 92.18% | 91.09% | 91.32% |
| 8 | 92.23% | 91.00% | 91.18% |
| **16** | **92.39%** | **91.51%** | **91.74%** |
| 32 | 92.49% | 91.18% | 91.60% |
*Wniosek: Najlepszy balans między uogólnianiem a dopasowaniem uzyskano dla 16 neuronów.*

### 2. Współczynnik uczenia (Learning Rate)
| LR | Train Acc | Test Acc | Najlepszy wynik |
| :--- | :---: | :---: | :---: |
| 0.01 | 84.15% | 84.11% | 85.40% |
| 0.05 | 91.75% | 91.23% | 91.32% |
| **0.1** | **92.23%** | **91.05%** | **91.18%** |
| 0.5 | 93.46% | 90.27% | 90.50% |
*Wniosek: LR=0.1 zapewnia najszybszą stabilną zbieżność. Przy 0.5 widać początki przeuczenia (rozjazd wyników Train/Test).*

### 3. Liczba epok
| Epoki | Train Acc | Test Acc | Najlepszy wynik |
| :--- | :---: | :---: | :---: |
| 100 | 77.15% | 77.55% | 85.54% |
| 500 | 91.77% | 90.86% | 91.18% |
| 1000 | 92.32% | 91.09% | 91.32% |
| **2000** | **92.73%** | **91.46%** | **91.60%** |

### 4. Wielkość próby testowej
| Test Size | Train Acc | Test Size | Najlepszy wynik |
| :--- | :---: | :---: | :---: |
| 10% | 92.12% | 91.92% | 93.39% |
| **20%** | **92.14%** | **92.10%** | **92.56%** |
| 30% | 92.58% | 91.15% | 91.92% |
| 50% | 92.65% | 90.78% | 91.13% |

### 5. Funkcja aktywacji
| Funkcja | Train Acc | Test Acc | Najlepszy wynik |
| :--- | :---: | :---: | :---: |
| **relu** | **92.16%** | **91.18%** | **91.46%** |
| sigmoid | 91.48% | 91.09% | 91.32% |
| tanh | 92.09% | 90.73% | 90.91% |
| **leaky_relu** | **92.30%** | **91.18%** | **91.74%** |

### 6. Architektura sieci (Głębokość)
| Architektura (warstwy) | Train Acc | Test Acc |
| :--- | :---: | :---: |
| [36, 1] | 91.38% | 90.91% |
| **[36, 8, 1]** | **92.19%** | **91.18%** |
| [36, 8, 4, 1] | 61.75% | 62.90% |
| [36, 8, 8, 4, 1] | 60.61% | 61.85% |
*Ważne: Przy głębszych sieciach (powyżej 1 warstwy ukrytej) bez optymalizatorów sieć traci skuteczność (zjawisko zanikającego gradientu).*

### 7. Metoda uczenia (Batch Size)
| Batch Size | Train Acc | Test Acc |
| :--- | :---: | :---: |
| **32** | **94.31%** | **89.67%** |
| 128 | 92.80% | 91.05% |
| 512 | 92.08% | 90.73% |
| Full-Batch | 77.08% | 77.50% |

### 8. Skala początkowych wag
| Skala | Train Acc | Test Acc |
| :--- | :---: | :---: |
| 0.001 | 92.21% | 90.91% |
| **0.01** | **92.30%** | **91.23%** |
| 0.1 | 92.53% | 91.18% |
| 1.0 | 88.84% | 87.51% |

---

## CZĘŚĆ 2: Uczenie Maszynowe (UM)
*Wykorzystanie gotowych bibliotek (Scikit-Learn).*

### 1. K-Najbliższych Sąsiadów (k-NN)
| Parametr (Sąsiedzi) | Train Acc | Test Acc |
| :--- | :---: | :---: |
| 3 | 92.11% | 83.75% |
| **5** | **89.70%** | **85.81%** |
| 7 | 88.67% | 84.57% |
| 9 | 87.74% | 84.57% |

### 2. Drzewo Decyzyjne (Decision Tree)
| Głębokość | Train Acc | Test Acc |
| :--- | :---: | :---: |
| **3** | **89.57%** | **89.12%** |
| 5 | 91.43% | 88.71% |
| 10 | 96.69% | 87.19% |
| Brak limitu | 100.00% | 86.09% |
*Wniosek: Drzewo bez limitu głębokości idealnie dopasowuje się do danych treningowych (100%), ale słabo radzi sobie z nowymi danymi (overfitting).*

### 3. Las Losowy (Random Forest)
| Liczba drzew | Train Acc | Test Acc |
| :--- | :---: | :---: |
| 10 | 99.55% | 89.39% |
| **50** | **100.00%** | **90.50%** |
| 100 | 100.00% | 90.50% |
| 200 | 100.00% | 89.67% |

### 4. Maszyna Wektorów Nośnych (SVM)
| Jądro | Train Acc | Test Acc |
| :--- | :---: | :---: |
| linear | 91.53% | 90.36% |
| poly | 91.53% | 87.88% |
| **rbf** | **93.53%** | **90.63%** |
| sigmoid | 84.09% | 83.61% |