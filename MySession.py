class MySession:
    """Session'ları temsil eden sınıf."""
    def __init__(self, laps, results, name):
        self.laps = laps
        self.results = results
        self.name = name

    def copy(self):
        # self.laps ve self.results gibi nesnelerin kopyalarını alıyoruz
        return MySession(
            laps=self.laps.copy(),  # Eğer laps bir pandas DataFrame ise
            results=self.results.copy(),  # Eğer results bir pandas DataFrame ise
            name=self.name
        )