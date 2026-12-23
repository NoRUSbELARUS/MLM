tup = (1, 2, 3, 4, 5, 6, 7, 8, 9)

even_tup = [x for x in tup if x % 2 == 0]

if even_tup:
    print("Наименьший четный:", min(even_tup))
else:
    print("Результат:", tup[0])