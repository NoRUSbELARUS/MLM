class Car:
    def __init__(self, speed, color, name, is_police=False):
        self.speed = speed
        self.color = color
        self.name = name
        self.is_police = is_police

    def go(self):
        print(f"Машина {self.name} поехала.")

    def stop(self):
        print(f"Машина {self.name} остановилась.")

    def turn(self, direction):
        print(f"Машина {self.name} повернула на {direction}.")

    def show_speed(self):
        print(f"Текущая скорость машины {self.name}: {self.speed} км/ч.")

class TownCar(Car):
    def show_speed(self):
        super().show_speed()
        if self.speed > 60:
            print(f"Внимание! Превышение скорости для {self.name} (ограничение 60 км/ч).")

class SportCar(Car):
    pass

class WorkCar(Car):
    def show_speed(self):
        super().show_speed()
        if self.speed > 40:
            print(f"Внимание! Превышение скорости для {self.name} (ограничение 40 км/ч).")


class PoliceCar(Car):
    def __init__(self, speed, color, name):
        super().__init__(speed, color, name, is_police=True)

town = TownCar(70, "Красный", "Городская")
sport = SportCar(150, "Желтый", "Спортивная")
work = WorkCar(50, "Белый", "Рабочая")
police = PoliceCar(100, "Синий", "Полицейская")

town.go()
town.show_speed()

work.turn("направо")
work.show_speed()

sport.show_speed()

print(f"Машина {police.name} является полицейской: {police.is_police}")