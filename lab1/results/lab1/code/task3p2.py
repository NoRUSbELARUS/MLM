def swap_columns(matrix, i, j):
    try:
        for row in matrix:
            row[i], row[j] = row[j], row[i]
        return matrix
    except IndexError:
        return "Ошибка: Индекс выходит за границы массива."

try:
    n, m = map(int, input("Введите размер n m: ").split())
    matrix = [list(map(int, input().split())) for _ in range(n)]
    i, j = map(int, input("Введите i и j (через пробел): ").split())
    
    result = swap_columns(matrix, i, j)
    for row in result: print(row)
except Exception as e:
    print(f"Ошибка ввода: {e}")