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

class SessionProcessor(ABC):
    """
    Abstract base class for processing F1 session data.
    Handles both feature (X) and target (y) processing in a centralized way.
    """
    def __init__(self, number_of_laps):
        self.number_of_laps = number_of_laps
        self.required_columns = [
            "LapTime", "DriverNumber", "TyreLife", 
            "SpeedI1", "SpeedI2", "SpeedST", "SpeedFL",
            "Sector1Time", "Sector2Time", "Sector3Time",
            "Position", "DidLeaveRace"
        ]

    @abstractmethod
    def process_features(self, session):
        """Process X features from a session"""
        pass

    @abstractmethod
    def process_target(self, session):
        """Process y target from a session"""
        pass

    def preprocess_session(self, session):
        """Common preprocessing steps for all sessions"""
        # Select required columns
        session.laps = session.laps[self.required_columns]
        
        # Sort by driver number
        session.laps['DriverNumber'] = session.laps['DriverNumber'].astype(int)
        session.results['DriverNumber'] = session.results['DriverNumber'].astype(int)
        session.laps = session.laps.sort_values(by="DriverNumber")
        session.results = session.results.sort_values(by="DriverNumber")
        
        # Reduce laps
        df = session.laps
        grouped = df.groupby("DriverNumber", sort=False)
        list_of_dfs = [group.head(self.number_of_laps) for _, group in grouped]
        session.laps = pd.concat(list_of_dfs, ignore_index=True)
        
        # Scale numerical data
        session = self._scale_data(session)
        
        # Convert to numeric
        session.laps = session.laps.astype(np.float32)
        session.results["Position"] = session.results["Position"].astype(np.float32)
        
        return session

    def _scale_data(self, session):
        """Scale numerical features in the session"""
        laps_df = session.laps.copy()
        
        # LapTime: Z-score normalization
        mean_lap = laps_df['LapTime'].mean()
        std_lap = laps_df['LapTime'].std()
        if std_lap == 0:
            laps_df['LapTime'] = 0
        else:
            laps_df['LapTime'] = (laps_df['LapTime'] - mean_lap) / std_lap
        
        # Speed columns: Min-Max normalization
        speed_columns = [col for col in laps_df.columns if col.startswith('Speed')]
        for col in speed_columns:
            min_speed = laps_df[col].min()
            max_speed = laps_df[col].max()
            if max_speed == min_speed:
                laps_df[col] = 0.5
            else:
                laps_df[col] = (laps_df[col] - min_speed) / (max_speed - min_speed)
        
        # TyreLife: Log transformation
        if 'TyreLife' in laps_df.columns:
            laps_df['TyreLife'] = np.log1p(laps_df['TyreLife'])
        
        # Sector times: Min-Max normalization
        sector_columns = [col for col in laps_df.columns if col.startswith('Sector') and not col.endswith('SessionTime')]
        for col in sector_columns:
            min_val = laps_df[col].min()
            max_val = laps_df[col].max()
            if max_val == min_val:
                laps_df[col] = 0.5
            else:
                laps_df[col] = (laps_df[col] - min_val) / (max_val - min_val)
        
        session.laps = laps_df
        return session

    def process_sessions(self, sessions):
        """Process multiple sessions and split into train/test"""
        # Filter sessions with enough laps
        valid_sessions = [
            session for session in sessions 
            if not (int(max(session.laps["LapNumber"].unique())) < self.number_of_laps)
        ]
        
        # Split into train/test
        train_sessions, test_sessions = train_test_split(
            valid_sessions, test_size=0.1, random_state=42
        )
        
        # Process training data
        X_train = []
        y_train = []
        for session in train_sessions:
            processed_session = self.preprocess_session(deepcopy(session))
            X = self.process_features(processed_session)
            y = self.process_target(processed_session)
            X_train.append(X)
            y_train.append(y)
        
        # Process test data
        test_data = []
        for session in test_sessions:
            processed_session = self.preprocess_session(deepcopy(session))
            X = self.process_features(processed_session)
            y = self.process_target(processed_session)
            test_data.append(TestData(X, y, processed_session))
        
        return np.array(X_train), np.array(y_train), np.array(test_data)

class DataPrep:
    def __init__(self, sessions, number_of_laps, x_strategy, y_strategy):
        """
        Parameters:
        -----------
        sessions : list
            List of session objects
        number_of_laps : int
            Number of laps to use
        x_strategy : DataProcessingStrategy
            Strategy for processing input features
        y_strategy : YProcessingStrategy
            Strategy for processing target values
        """
        self.sessions = [session for session in sessions]
        self.number_of_laps = number_of_laps
        self.x_strategy = x_strategy
        self.y_strategy = y_strategy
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
        X = []
        for session in self.train_sessions:
            x = self.x_strategy.process_data(session)
            X.append(x)
        self.X = np.array(X)
        self.y = self.y_strategy.create_training_y(self.train_sessions)

    def _create_test_set(self):
        test_data = []
        for session in self.test_sessions:
            x = self.x_strategy.process_data(session)
            y = self.y_strategy.process_y(session)
            test_data.append(TestData(x, y, deepcopy(session)))
        self.test_sessions = np.array(test_data)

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

class Session2DProcessor(SessionProcessor):
    """
    Processes session data into 2D format.
    Each driver's laps are flattened into a single row.
    """
    def process_features(self, session):
        """
        Convert session laps into 2D format.
        Returns a 2D array where each row represents all laps of a driver concatenated.
        """
        # Group by driver
        grouped = session.laps.groupby("DriverNumber")
        
        # Process each driver's data
        features_list = []
        for _, driver_laps in grouped:
            # Remove DriverNumber and Position columns for features
            feature_cols = [col for col in driver_laps.columns 
                          if col not in ["DriverNumber", "Position"]]
            
            # Flatten all laps into a single row
            driver_features = driver_laps[feature_cols].values.flatten()
            features_list.append(driver_features)
        
        return np.array(features_list)

    def process_target(self, session):
        """
        Extract final positions as target values.
        Returns a 1D array of positions.
        """
        # Sort results by DriverNumber to match the order in features
        sorted_results = session.results.sort_values("DriverNumber")
        return sorted_results["Position"].values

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

# Y Processing Strategy Pattern
class YProcessingStrategy(ABC):
    @abstractmethod
    def process_y(self, session):
        """Process y values from a single session"""
        pass

    @abstractmethod
    def create_training_y(self, sessions):
        """Create training y values from multiple sessions"""
        pass

    @abstractmethod
    def create_test_y(self, sessions):
        """Create test y values from multiple sessions"""
        pass

class BasicYStrategy(YProcessingStrategy):
    """
    En basit Y processing stratejisi.
    Pozisyonları direkt olarak kullanır, herhangi bir dönüşüm uygulamaz.
    """
    def process_y(self, session):
        """
        Tek bir oturumdan pozisyon değerlerini alır.
        DriverNumber'a göre sıralı olmasını sağlar.
        """
        sorted_results = session.results.sort_values("DriverNumber")
        return sorted_results["Position"].values

    def create_training_y(self, sessions):
        """
        Tüm eğitim oturumlarından y değerlerini toplar.
        """
        y = []
        for session in sessions:
            y.append(self.process_y(session))
        return np.array(y)

    def create_test_y(self, sessions):
        """
        Tüm test oturumlarından y değerlerini toplar.
        """
        y = []
        for session in sessions:
            y.append(self.process_y(session))
        return np.array(y)

class OneHotYStrategy(YProcessingStrategy):
    """
    Converts position values to one-hot encoded format.
    For example, position 1 becomes [1,0,0,...,0],
    position 20 becomes [0,0,0,...,1]
    """
    def process_y(self, session):
        """
        Convert positions to one-hot encoded format for a single session.
        Returns a 2D array where each row is a one-hot encoded position.
        """
        sorted_results = session.results.sort_values("DriverNumber")
        positions = sorted_results["Position"].values
        
        # Create one-hot encoded array
        n_drivers = len(positions)
        one_hot = np.zeros((n_drivers, n_drivers))
        
        # For each position, set 1 at the corresponding index (position-1)
        for i, pos in enumerate(positions):
            one_hot[i, int(pos)-1] = 1
            
        return one_hot

    def create_training_y(self, sessions):
        """
        Create one-hot encoded y values from multiple training sessions.
        Returns a 3D array: (n_sessions, n_drivers, n_positions)
        """
        y = []
        for session in sessions:
            y.append(self.process_y(session))
        return np.array(y)

    def create_test_y(self, sessions):
        """
        Create one-hot encoded y values from multiple test sessions.
        Returns a 3D array: (n_sessions, n_drivers, n_positions)
        """
        y = []
        for session in sessions:
            y.append(self.process_y(session))
        return np.array(y)

class Data2DProcessingStrategy(DataProcessingStrategy):
    def __init__(self, y_strategy=None):
        self.y_strategy = y_strategy

    def process_data(self, session):
        return session.laps.to_numpy()

    def create_training_data(self, sessions):
        X = []
        for session in sessions:
            x = self.process_data(session)
            X.append(x)
        
        # Use y_strategy if provided, otherwise use default behavior
        if self.y_strategy:
            y = self.y_strategy.create_training_y(sessions)
        else:
            y = []
            for session in sessions:
                y.append(session.results["Position"].to_numpy())
            y = np.array(y)
            
        return np.array(X), y

    def create_test_data(self, sessions):
        test_data = []
        for session in sessions:
            x = self.process_data(session)
            # Use y_strategy if provided, otherwise use default behavior
            if self.y_strategy:
                y = self.y_strategy.process_y(session)
            else:
                y = session.results["Position"].to_numpy()
            test_data.append(TestData(x, y, deepcopy(session)))
        return np.array(test_data)

class Data3DProcessingStrategy(DataProcessingStrategy):
    def __init__(self, number_of_laps, y_strategy=None):
        self.number_of_laps = number_of_laps
        self.y_strategy = y_strategy

    def process_data(self, session):
        data = session.laps.to_numpy()
        n_features = data.shape[1]
        df = session.laps
        array = df.values
        reshaped_array = array.reshape(len(df) // 20, 20, n_features)
        return reshaped_array

    def create_training_data(self, sessions):
        X = []
        for session in sessions:
            x = self.process_data(session)
            X.append(x)
        
        # Use y_strategy if provided, otherwise use default behavior
        if self.y_strategy:
            y = self.y_strategy.create_training_y(sessions)
        else:
            y = []
            for session in sessions:
                y_data = session.results["Position"].to_numpy()
                y.append(y_data)
            y = np.array(y)
            
        return np.array(X), y

    def create_test_data(self, sessions):
        test_data = []
        for session in sessions:
            x = self.process_data(session)
            # Use y_strategy if provided, otherwise use default behavior
            if self.y_strategy:
                y = self.y_strategy.process_y(session)
            else:
                y = session.results["Position"].to_numpy()
            test_data.append(TestData(x, y, deepcopy(session)))
        return np.array(test_data)

# Usage example:
"""
# Y stratejisini oluştur
y_strategy = OneHotYStrategy()

# X stratejisini oluştur ve y_strategy'yi constructor'da ver
x_strategy = Data2DProcessingStrategy(y_strategy=y_strategy)  # veya Data3DProcessingStrategy(number_of_laps=20, y_strategy=y_strategy)

# DataPrep instance'ını oluştur
data_prep = DataPrep(
    sessions=your_sessions,
    number_of_laps=20,
    x_strategy=x_strategy,
    y_strategy=y_strategy
)

# Veriyi hazırla
data_prep.prepare()

# İşlenmiş veriye eriş
X_train = data_prep.X  # Şekil: (yarış_sayısı, sürücü_sayısı, özellik_sayısı * tur_sayısı)
y_train = data_prep.y  # Şekil: (yarış_sayısı, sürücü_sayısı, pozisyon_sayısı)
test_data = data_prep.test_sessions  # TestData objelerinin array'i
"""
        
        






    




    