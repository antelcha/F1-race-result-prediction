'''
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer

class TestData:

    def __init__(self, x, y, name):
        self.x = x
        self.y = y
        self.name = name

# DataPrep Sınıfı
class DataPrep:
    def __init__(self, sessions, number_of_laps):
        """
        DataPrep sınıfı constructor'ı
        
        Parameters:
        -----------
        sessions : list
            İşlenecek yarış oturumlarının listesi
        number_of_laps : int
            Model eğitimi için kullanılacak tur sayısı
        """
        self.sessions = [session for session in sessions] # Orjinal oturumları saklıyoruz
        self.number_of_laps = number_of_laps
        self.X = []
        self.y = []
        self.test_sessions = []
        self.train_sessions = []
        self.feature_num = 10

        

    
    # birinci çağırılacak
    def _select_relevant_sessions(self):
        temp = []

        for i in self.sessions:
            if not (int(max(i.laps["LapNumber"].unique())) < self.number_of_laps):
                i.results = i.results.set_index("DriverNumber").reindex(i.laps["DriverNumber"].unique()).reset_index()

                temp.append(i)

        
        self.sessions = temp
        



    # ikinci çağırılacak
    def _seperate_test_sessions(self):
        
        train_data, test_data = train_test_split(self.sessions, test_size=0.4, random_state=42)
        self.train_sessions = train_data
        self.test_sessions = test_data



    # üçüncü çağırılacak
    def _reduce_laps(self,session):

        df = session.laps
        grouped = df.groupby("DriverNumber", sort=False)
        

        list_of_dfs = [group.head(self.number_of_laps) for _, group in grouped]

        final_df = pd.concat(list_of_dfs, ignore_index=True)

        session.laps = final_df
        return session

    # dördüncü çağırılacak
    def _convert_to_numeric(self,session):

        laps_df = session.laps
        results_df = session.results
        results_df["Position"] = results_df["Position"].astype(np.float32)
        laps_df = laps_df.astype(np.float32)


        session.laps = laps_df
        session.results = results_df
        return session
    
    # beşinci çağırılacak
    def _scale_data(self, session):
        """
        Oturum verisini güvenli bir şekilde ölçeklendirir.
        
        Parameters:
        -----------
        session : SessionObject
            Verileri ölçeklendirilecek yarış oturumu
            
        Returns:
        --------
        session : SessionObject
            Ölçeklendirilmiş verilere sahip yarış oturumu
        """
        # Laps dataframe'ini kopyala
        laps_df = session.laps.copy()
        
        # İşlenecek numerik sütunları belirle (Position, DriverNumber, LapNumber hariç)
        numeric_cols = laps_df.select_dtypes(include=['float32', 'float64', 'int32', 'int64']).columns.tolist()
        exclude_cols = ['Position', 'DriverNumber', 'LapNumber']
        cols_to_scale = [col for col in numeric_cols if col not in exclude_cols]
        
        # Z-score normalizasyonu kullan (daha kararlı)
        for col in cols_to_scale:
            # NaN değerleri medyan ile doldur (ortalamadan daha kararlı)
            if laps_df[col].isnull().sum() > 0:
                median_val = laps_df[col].median()
                laps_df[col] = laps_df[col].fillna(median_val)
            
            # Z-score normalizasyonu uygula, ancak sıfıra bölünmeyi kontrol et
            mean_val = laps_df[col].mean()
            std_val = laps_df[col].std()
            
            # Standart sapma sıfırdan büyükse normalize et, değilse dokunma
            if std_val > 1e-6:  # Numeric stability için küçük bir epsilon değeri kullan
                laps_df[col] = (laps_df[col] - mean_val) / std_val
            else:
                # Standart sapma çok küçükse, sadece ortalamayı çıkar
                laps_df[col] = laps_df[col] - mean_val
        
        # Güncellenen dataframe'i session'a ata
        session.laps = laps_df
        
        # NaN kontrolü yap - hata ayıklama için
        if laps_df.isnull().any().any():
            print(f"UYARI: Ölçekleme sonrası NaN değerler tespit edildi.")
            # NaN değerleri 0 ile doldur - son çare
            laps_df = laps_df.fillna(0)
            session.laps = laps_df
        
        return session


    # altıncı çağırılacak
    def _create_train_set(self):
        for session in self.train_sessions:


            x = session.laps.to_numpy()
            
            y = session.results["Position"].to_numpy()


            self.X.append(x)
            self.y.append(y)
        self.X = np.array(self.X)
        self.y = np.array(self.y)

    def _create_test_set(self):
        temp = []

        for session in self.test_sessions:
            x = session.laps.to_numpy()
            y = session.results["Position"].to_numpy()
            name = session.name
            data = TestData(x,y,name)
            temp.append(data)
            
        self.test_sessions = np.array(temp)
    
    def _sort_alphabetically(self):
        for i in self.sessions:
            # Convert DriverNumber to integer before sorting
            i.laps['DriverNumber'] = i.laps['DriverNumber'].astype(int)
            i.results['DriverNumber'] = i.results['DriverNumber'].astype(int)
            
            # Sort by DriverNumber
            laps = i.laps.sort_values(by="DriverNumber")
            results = i.results.sort_values(by="DriverNumber")
            
            # Assign back to the object
            i.laps = laps
            i.results = results


            
        

    def prepare(self):
        self._select_relevant_sessions()
        self._sort_alphabetically()

        self._seperate_test_sessions()


        ## sadece train sessionlar için

        temp = []
        for train_session in self.train_sessions:
            output = self._scale_data(train_session)
            output = self._reduce_laps(output)
            output = self._convert_to_numeric(output)
            
            temp.append(output)
        self.train_sessions = temp
        self._create_train_set()
        
        temp = []
        for test_session in self.test_sessions:
            output = self._scale_data(test_session)
            output = self._reduce_laps(output)
            output = self._convert_to_numeric(output)

            temp.append(output)
        self.test_sessions = temp
        self._create_test_set()
        print(f"Data preparation has completed\n")
        print(f"Shapes:")
        print(f"x_train: {self.X.shape}")
        print(f"y_train: {self.y.shape}")
        print(f"test sessions: {self.test_sessions.shape}")
        
        

        
        

'''

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from copy import deepcopy

class TestData:
    def __init__(self, x, y, original_session):
        """
        Parameters:
        -----------
        x : numpy.ndarray
            Input features
        y : numpy.ndarray
            Target values (positions)
        original_session : Session
            The original session object with all its data
        """
        self.x = x
        self.y = y
        self.original_session = original_session

# Abstract Strategy
class DataProcessingStrategy(ABC):
    @abstractmethod
    def process_data(self, session):
        pass

    @abstractmethod
    def create_training_data(self, sessions):
        pass

    @abstractmethod
    def create_test_data(self, sessions):
        pass

class Data2DProcessingStrategy(DataProcessingStrategy):
    def process_data(self, session):
        return session.laps.to_numpy()

    def create_training_data(self, sessions):
        X = []
        y = []
        for session in sessions:
            x = self.process_data(session)
            y.append(session.results["Position"].to_numpy())
            X.append(x)
        return np.array(X), np.array(y)

    def create_test_data(self, sessions):
        test_data = []
        for session in sessions:
            x = self.process_data(session)
            y = session.results["Position"].to_numpy()
            test_data.append(TestData(x, y, deepcopy(session)))
        return np.array(test_data)

class Data3DProcessingStrategy(DataProcessingStrategy):
    def __init__(self, number_of_laps):
        self.number_of_laps = number_of_laps

    def process_data(self, session):
        data = session.laps.to_numpy()
        n_features = data.shape[1]
        n_drivers = len(session.results)
        n_laps_per_driver = self.number_of_laps



        df = session.laps

        array = df.values
        

        reshaped_array = array.reshape(len(df) // 20, 20, n_features)
        
        # Kontrol edelim
        print("Yeni şekil:", reshaped_array.shape)  
        return reshaped_array

    def create_training_data(self, sessions):
        X = []
        y = []
        for session in sessions:
            x = self.process_data(session)
            y_data = session.results["Position"].to_numpy()
            X.append(x)
            y.append(y_data)
        return np.array(X), np.array(y)

    def create_test_data(self, sessions):
        test_data = []
        for session in sessions:
            sess = self.process_data(session)
            x = sess
            y = session.results["Position"].to_numpy()
            test_data.append(TestData(x, y, deepcopy(session)))
        return np.array(test_data)

class DataPrep:
    def __init__(self, sessions, number_of_laps, strategy):
        """
        Parameters:
        -----------
        sessions : list
            List of session objects
        number_of_laps : int
            Number of laps to use
        
        """
        self.sessions = [session for session in sessions]
        self.number_of_laps = number_of_laps
        
        self.strategy = strategy

        self.X = []
        self.y = []
        self.test_sessions = []
        self.train_sessions = []
        self.feature_num = 10

    def _select_relevant_sessions(self):
        temp = []
        for i in self.sessions:
            if not (int(max(i.laps["LapNumber"].unique())) < self.number_of_laps):
                i.laps = i.laps[["LapTime", "DriverNumber", "TyreLife", "SpeedI1",  "SpeedI2", "SpeedST", "SpeedFL", "Sector1Time", "Sector2Time", "Sector3Time","Position", "DidLeaveRace"]]
                temp.append(i)
        self.sessions = temp

    def _seperate_test_sessions(self):
        train_data, test_data = train_test_split(self.sessions, test_size=0.1, random_state=42)
        self.train_sessions = train_data
        self.test_sessions = test_data

    def _reduce_laps(self, session):
        df = session.laps
        grouped = df.groupby("DriverNumber", sort=False)
        list_of_dfs = [group.head(self.number_of_laps) for _, group in grouped]
        final_df = pd.concat(list_of_dfs, ignore_index=True)
        session.laps = final_df
        return session

    def _convert_to_numeric(self, session):
        laps_df = session.laps
        results_df = session.results
        results_df["Position"] = results_df["Position"].astype(np.float32)
        laps_df = laps_df.astype(np.float32)
        session.laps = laps_df
        session.results = results_df
        return session

        # beşinci çağırılacak
    def _scale_data(self, session):
        """
        Oturum verisini normalize eder ve ölçeklendirir.
        
        Parameters:
        -----------
        session : SessionObject
            Verileri normalize edilecek yarış oturumu
            
        Returns:
        --------
        session : SessionObject
            Normalize edilmiş verilere sahip yarış oturumu
        """
        # Laps dataframe'ini kopyala
        laps_df = session.laps.copy()
        
        # LapTime: Z-skoru normalizasyonu
        mean_lap = laps_df['LapTime'].mean()
        std_lap = laps_df['LapTime'].std()
        if std_lap == 0:
            laps_df['LapTime'] = 0
        else:
            laps_df['LapTime'] = (laps_df['LapTime'] - mean_lap) / std_lap
        
        # Speed sütunları: Min-Max normalizasyonu
        speed_columns = [col for col in laps_df.columns if col.startswith('Speed')]
        for col in speed_columns:
            min_speed = laps_df[col].min()
            max_speed = laps_df[col].max()
            if max_speed == min_speed:
                laps_df[col] = 0.5
            else:
                laps_df[col] = (laps_df[col] - min_speed) / (max_speed - min_speed)
        
        # TyreLife: Logaritmik dönüşüm
        if 'TyreLife' in laps_df.columns:
            laps_df['TyreLife'] = np.log1p(laps_df['TyreLife'])
        
        # SectorTime sütunları: Min-Max normalizasyonu (SectorSessionTime hariç)
        sector_time_columns = [col for col in laps_df.columns if col.startswith('Sector') and not col.endswith('SessionTime')]
        for col in sector_time_columns:
            min_sector = laps_df[col].min()
            max_sector = laps_df[col].max()
            if max_sector == min_sector:
                laps_df[col] = 0.5
            else:
                laps_df[col] = (laps_df[col] - min_sector) / (max_sector - min_sector)
        
        # Güncellenen dataframe'i session'a ata
        session.laps = laps_df
        
        return session

    def _sort_alphabetically(self):
        for i in self.sessions:
            i.laps['DriverNumber'] = i.laps['DriverNumber'].astype(int)
            i.results['DriverNumber'] = i.results['DriverNumber'].astype(int)
            
            laps = i.laps.sort_values(by="DriverNumber")
            results = i.results.sort_values(by="DriverNumber")
            
            i.laps = laps
            i.results = results

    def _create_train_set(self):
        self.X, self.y = self.strategy.create_training_data(self.train_sessions)

    def _create_test_set(self):
        self.test_sessions = self.strategy.create_test_data(self.test_sessions)

    def prepare(self):
        self._select_relevant_sessions()
        self._sort_alphabetically()
        self._seperate_test_sessions()

        # Process training sessions
        temp = []
        for train_session in self.train_sessions:
            output = self._scale_data(train_session)
            output = self._reduce_laps(output)
            output = self._convert_to_numeric(output)
            temp.append(output)
        self.train_sessions = temp
        self._create_train_set()
        
        # Process test sessions
        temp = []
        for test_session in self.test_sessions:
            output = self._scale_data(test_session)
            output = self._reduce_laps(output)
            output = self._convert_to_numeric(output)
            temp.append(output)
        self.test_sessions = temp
        self._create_test_set()
        
        print(f"Data preparation has completed\n")
        print(f"Shapes:")
        print(f"x_train: {self.X.shape}")
        print(f"y_train: {self.y.shape}")
        print(f"test sessions: {self.test_sessions.shape}")

# Usage example:
"""
# For 2D data processing
data_prep_2d = DataPrep(sessions, number_of_laps, strategy_type="2d")
data_prep_2d.prepare()

# For 3D data processing
data_prep_3d = DataPrep(sessions, number_of_laps, strategy_type="3d")
data_prep_3d.prepare()
"""
        
        






    





