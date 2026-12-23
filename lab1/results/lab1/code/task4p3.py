class Library:
    total_libraries = 0

    def __init__(self, name, city):
        self.name = name
        self.city = city
        self.books = []
        Library.total_libraries += 1

    def add_book(self, book_title):
        self.books.append(book_title)
        print(f"В библиотеку '{self.name}' добавлена книга: {book_title}")

    @classmethod
    def get_total_count(cls):
        return f"Всего в сети открыто библиотек: {cls.total_libraries}"

    @staticmethod
    def validate_isbn(isbn):
        """Просто проверяет, состоит ли ISBN из 10 цифр"""
        if len(isbn) == 10 and isbn.isdigit():
            return True
        return False

lib1 = Library("Центральная", "Москва")
lib2 = Library("Городская", "СПб")

lib1.add_book("Мастер и Маргарита")
lib2.add_book("Преступление и наказание")

print(Library.get_total_count())

isbn_code = "1234567890"
if Library.validate_isbn(isbn_code):
    print(f"ISBN {isbn_code} прошел проверку.")
else:
    print(f"ISBN {isbn_code} неверный.")