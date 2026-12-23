word = input("Набор букв: ")

lower_pair = 0
upper_pair = 0

for i in range(len(word) - 1):
    if word[i].islower() and word[i + 1].islower():
        lower_pair += 1
    elif word[i].isupper() and word[i + 1].isupper():
        upper_pair += 1

print(f"Кол-во пар нижнего регистра - {lower_pair}, верхнего - {upper_pair}")
print(f"Кол-во бука в слове - {len(word)}")