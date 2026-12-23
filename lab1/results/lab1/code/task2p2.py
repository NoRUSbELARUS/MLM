def process_data(data):
    try:
        if isinstance(data, dict):
            asc = dict(sorted(data.items(), key=lambda item: item[1]))
            desc = dict(sorted(data.items(), key=lambda item: item[1], reverse=True))
            return f"Возрастание: {asc}, Убывание: {desc}"
        
        elif isinstance(data, list):
            letters = sum(1 for i in data if str(i).isalpha())
            numbers = sum(1 for i in data if str(i).isdigit())
            return f"Букв: {letters}, Чисел: {numbers}"
        
        elif isinstance(data, (int, float)):
            if data < 2: return "Не простое"
            for i in range(2, int(data**0.5) + 1):
                if data % i == 0: return "Не простое"
            return "Простое"
        
        elif isinstance(data, str):
            words = data.split()
            palindromes = [w for w in words if w == w[::-1]]
            return f"Палиндромы: {palindromes}"
            
    except Exception as e:
        return f"Ошибка обработки: {e}"
    finally:
        print("Операция завершена.")


print(process_data({"a": 3, "b": 1}))
print(process_data(["a", 1, "b", 2]))
print(process_data(7))
print(process_data("radar level ok"))