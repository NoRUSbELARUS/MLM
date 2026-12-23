list = [1, 2, 0, 3, -2, 3, -9, 1, 0, - 4, 2, 0]

sumpos = 0

for i in range(len(list)):
    if (list[i] > 0):
        sumpos += list[i]

count_zeros = 0
total = 0

for x in list:
    if x == 0:
        count_zeros += 1
        if count_zeros == 2: 
            break 
    elif count_zeros == 1:
        total += x

print(f"Сумма положительных - {sumpos}")  
if (count_zeros == 2):
    print(f"Сумма между нолями - {total}")   
else: print("0")   