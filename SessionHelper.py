import os
import pickle


class SessionHelper:
    def __init__(self, folder_path, suffix=""):
        """
        SessionHelper sınıfı, verilen klasördeki .pkl dosyalarını yüklemek ve yönetmek için kullanılır.
        """
        self.folder_path = folder_path
        self.suffix = suffix

    def _construct_file_name(self, year, name):
        """
        Yıl ve isimden dosya adını oluşturur.
        """
        name_splitted = "_".join(name.split(" "))  # Boşlukları "_" ile değiştir
        return f"{year}_{name_splitted}_Grand_Prix_Race.pkl"


    def get_session(self, year, name):
        """
        Belirli bir yıl ve ad ile bir oturumu yükler.
        """
        file_name = self._construct_file_name(year, name)
        file_path = os.path.join(self.folder_path, file_name)

        if not os.path.exists(file_path):
            print(f"{file_name} bulunamadı.")
            return None

        try:
            with open(file_path, 'rb') as f:
                session = pickle.load(f)

               
            print(f"{file_name} başarıyla yüklendi.")
            return session
        except Exception as e:
            print(f"Error loading {file_name}: {e}")
            return None


    def get_all_sessions(self):
        """
        Klasördeki tüm oturum dosyalarını yükler ve bir liste olarak döndürür.
        """
        pkl_files = [f for f in os.listdir(self.folder_path) if f.endswith('.pkl')]
        sessions = []
    
        total_files = len(pkl_files)  # Toplam dosya sayısı
        for index, pkl_file in enumerate(pkl_files, start=1):
            file_path = os.path.join(self.folder_path, pkl_file)
            try:
                with open(file_path, 'rb') as f:
                    session = pickle.load(f)
                    sessions.append(session)
                print(f"{pkl_file} başarıyla yüklendi. [{index}/{total_files}] ")
            except Exception as e:
                print(f"Error loading {pkl_file}: {e} [{index}/{total_files}]")
    
        print(f"Toplam {len(sessions)} oturum başarıyla yüklendi.")
        return sessions

    def save_session(self, year, name, session_data):
        """
        Belirtilen yıl ve isimle bir oturumu .pkl dosyası olarak kaydeder.
        Eğer aynı isimde bir dosya varsa üzerine yazar.
        """
        file_name = self._construct_file_name(year, name)
        file_path = os.path.join(self.folder_path, file_name)
    
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(session_data, f)
            print(f"{file_name} başarıyla kaydedildi.")
        except Exception as e:
            print(f"Error saving {file_name}: {e}")
        
    def get_sessions_by_year(self, year):
        """
        Belirtilen yıl için oturumları yükler ve bir liste olarak döndürür.
        """
        pkl_files = [f for f in os.listdir(self.folder_path) if f.startswith(f"{year}_") and f.endswith('.pkl')]
        sessions = []
    
        for pkl_file in pkl_files:
            file_path = os.path.join(self.folder_path, pkl_file)
            try:
                with open(file_path, 'rb') as f:
                    session = pickle.load(f)

                    sessions.append(session)
                print(f"{pkl_file} başarıyla yüklendi.")
            except Exception as e:
                print(f"Error loading {pkl_file}: {e}")
    
        print(f"Toplam {len(sessions)} oturum {year} yılına ait başarıyla yüklendi.")
        return sessions
