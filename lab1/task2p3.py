class Country:
    def __init__(self, name, capital, area, population):
        self.name = name
        self.capital = capital
        self.area = area
        self.population = population

    def __repr__(self):
        return f"{self.name} (Столица: {self.capital}, Площадь: {self.area} км², Население: {self.population} млн)"

countries = [
    Country("Россия", "Москва", 17100000, 144),
    Country("Китай", "Пекин", 9600000, 1410),
    Country("Франция", "Париж", 551000, 67),
    Country("Германия", "Берлин", 357000, 83),
    Country("Индия", "Нью-Дели", 3287000, 1380)
]

def find_by_area(country_list, min_area):
    """Возвращает список стран, площадь которых больше или равна заданной"""
    return [c for c in country_list if c.area >= min_area]

def find_by_population(country_list, min_population):
    """Возвращает список стран, население которых больше или равно заданному"""
    return [c for c in country_list if c.population >= min_population]

min_area_val = 1000000
result_area = find_by_area(countries, min_area_val)
print(f"--- Страны с площадью от {min_area_val} км² ---")
for country in result_area:
    print(country)

min_pop_val = 100
result_pop = find_by_population(countries, min_pop_val)
print(f"\n--- Страны с населением от {min_pop_val} млн чел ---")
for country in result_pop:
    print(country)