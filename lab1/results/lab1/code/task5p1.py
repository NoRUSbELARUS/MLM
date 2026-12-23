shop = {
    "Масляный фильтр": ["Фильтр для очистки масла", 350, 12],
    "Тормозная колодка": ["Элемент тормозной системы", 1200, 8],
    "Свеча зажигания": ["Деталь для воспламенения топлива", 450, 20],
    "Аккумулятор": ["Источник питания автомобиля", 5500, 5],
    "Ремень ГРМ": ["Приводной ремень газораспределения", 1800, 7],
}

def show_description():
    name = input("Введите название: ")
    if name in shop:
        print(f"{name} — {shop[name][0]}")
    else:
        print("Такого товара нет.")

def show_price():
    name = input("Введите название: ")
    if name in shop:
        print(f"{name} — {shop[name][1]} руб.")
    else:
        print("Такого товара нет.")

def show_quantity():
    name = input("Введите название: ")
    if name in shop:
        print(f"{name} — {shop[name][2]} шт.")
    else:
        print("Такого товара нет.")

def show_all():
    for name, info in shop.items():
        print(f"{name}: состав — {info[0]}, цена — {info[1]} руб., количество — {info[2]} шт.")

def buy():
    total = 0
    while True:
        name = input("Введите название товара (n — выход): ")
        if name == "n":
            break
        if name not in shop:
            print("Такого товара нет.")
            continue
        try:
            qty = int(input("Введите количество: "))
        except ValueError:
            print("Введите целое число.")
            continue
        if qty <= 0:
            print("Количество должно быть положительным.")
            continue
        if qty > shop[name][2]:
            print(f"Недостаточно товара. В наличии: {shop[name][2]} шт.")
            continue
        price = shop[name][1]
        total += price * qty
        shop[name][2] -= qty
        print(f"Куплено {name} x{qty} на {price * qty} руб.")
    print(f"Общая сумма покупки: {total} руб.")

while True:
    print("\n1. Просмотр описания")
    print("2. Просмотр цены")
    print("3. Просмотр количества")
    print("4. Вся информация")
    print("5. Покупка")
    print("6. До свидания")
    choice = input("Выберите пункт: ")

    if choice == "1":
        show_description()
    elif choice == "2":
        show_price()
    elif choice == "3":
        show_quantity()
    elif choice == "4":
        show_all()
    elif choice == "5":
        buy()
    elif choice == "6":
        print("До свидания!")
        break
    else:
        print("Неверный пункт меню.")