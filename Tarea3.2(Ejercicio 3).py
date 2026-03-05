import numpy as np
import matplotlib.pyplot as plt

def gauss_jordan_pivot_determinante(A, b):
    """
    Resuelve un sistema de ecuaciones Ax = b mediante el método de Gauss-Jordan con pivoteo parcial
    e imprime el determinante de A para verificar si el sistema tiene solución única.
    """
    n = len(A)
    # Matriz aumentada
    Ab = np.hstack([A, b.reshape(-1, 1)]).astype(float)
    
    # Cálculo del determinante de A
    det_A = np.linalg.det(A)
    
    # Verificar si el sistema es determinado o indeterminado
    if np.isclose(det_A, 0):
        mensaje = f"Determinante de A: {det_A:.5f}. El sistema es indeterminado o no tiene solución única."
        print(mensaje)
        return None, []
    
    mensaje = f"Determinante de A: {det_A:.5f}. El sistema tiene solución única."
    print(mensaje)
    
    errores = []
    
    # Aplicación del método de Gauss-Jordan con pivoteo
    for i in range(n):
        # Pivoteo parcial
        max_row = np.argmax(abs(Ab[i:, i])) + i
        if i != max_row:
            Ab[[i, max_row]] = Ab[[max_row, i]]

        # Normalización de la fila pivote
        Ab[i] = Ab[i] / Ab[i, i]

        # Eliminación en otras filas
        for j in range(n):
            if i != j:
                Ab[j] -= Ab[j, i] * Ab[i]
        
        # Cálculo del error en cada iteración (norma de la diferencia Ax - b)
        error_iter = np.linalg.norm(np.dot(A, Ab[:, -1]) - b)
        errores.append(error_iter)

    # Extraer la solución
    x = Ab[:, -1]
    return x, errores

# Definición del sistema de ecuaciones (10x10)
A = np.array([
    [2, -3, 4, -1, 5, -1, 2, -1, 3, -2],
    [-3, 2, 5, -1, 4, 2, -3, 1, -2, 5],
    [4, -1, 3, 2, -1, 0, 2, 5, -4, 1],
    [-1, -5, -2, 3, 4, 0, -2, 3, 1, -5],
    [3, -2, 5, -1, 4, 2, -2, 1, -5, 3],
    [2, 4, -3, 4, -5, 0, -2, -4, 3, 1],
    [-5, -1, 2, 3, 5, 2, 3, 0, -3, 4],
    [-1, -3, 2, -2, 4, 1, 2, 1, -1, 0],
    [2, 3, -1, 4, -2, 5, 3, 1, -2, -1],
    [-3, 2, 4, -1, 3, -2, 5, 1, 1, -4]
], dtype=float)

b = np.array([11, -10, 8, 6, 7, -9, 9, -5, 6, -8], dtype=float)

# Resolver el sistema
solucion, errores = gauss_jordan_pivot_determinante(A, b)

# Imprimir la solución si existe
if solucion is not None:
    print("Solución del sistema (x1, x2, ..., x10):")
    print(solucion)

# Graficar errores en función de las iteraciones
if errores:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(errores)+1), errores, marker="o", linestyle="-", color="red")
    plt.yscale("log")
    plt.xlabel("Iteración")
    plt.ylabel("Error (norma)")
    plt.title("Gráfico de error en función de las iteraciones")
    plt.grid(True)
    plt.savefig("errores_gauss_jordan.png")
    plt.show()