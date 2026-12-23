class Example:
    static_var1 = 10
    static_var2 = 20

    def __init__(self, dyn1, dyn2):
        self.dyn1 = dyn1
        self.dyn2 = dyn2

    def method_one(self):
        local_var = "Привет, это локальная переменная!"
        print(f"Вывод из первого метода: {local_var}")

    def method_two(self):
        return self.static_var1 + self.static_var2

    def method_three(self):
        return self.dyn1 ** self.dyn2

obj = Example(2, 3)

print(f"Результат второго метода (сумма): {obj.method_two()}")
print(f"Результат третьего метода (степень): {obj.method_three()}")

obj.method_one()

print(f"Переменная static_var1: {obj.static_var1}")