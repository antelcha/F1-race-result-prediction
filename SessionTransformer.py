from MySession import MySession

class SessionTransformer:
    """Session nesnelerini MySession nesnelerine dönüştürür."""
    def transform_to_mysessions(self, session_list):
        """Session listesi alır ve MySession nesneleri döner."""
        return [
            MySession(laps=session.laps, results=session.results, name=str(session))
            for session in session_list
        ]

