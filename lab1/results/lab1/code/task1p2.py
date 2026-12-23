def analyze_string(text):
    try:
        words = text.split()
        if not words:
            return 0, None
        
        longest_word = max(words, key=len)
        return len(words), longest_word
    except Exception as e:
        return f"Ошибка: {e}"

text = input("Введжите текст: ")
count, longest = analyze_string(text)
print(f"Самое длинное слово {longest}, количество слов {count}")