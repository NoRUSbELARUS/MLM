word1 = input("Первое слово - ")
word2 = input("Второе слово - ")

if sorted(word1) == sorted(word2):
    print("Слова - анаграммы")
else:
    print("Слова не анаграммы")