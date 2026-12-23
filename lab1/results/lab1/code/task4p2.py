def demo_exception():
    try:
        x = int(input("Введите число для деления 100 на него: "))
        result = 100 / x
        print(f"Результат: {result}")
    except ValueError:
        print("Ошибка: Нужно вводить только числа.")
    except ZeroDivisionError:
        print("Ошибка: На ноль делить нельзя.")
    finally:
        print("Блок finally: Эта часть кода выполняется всегда.")

demo_exception()