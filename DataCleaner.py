import pandas as pd

class DataClean:
    def __init__(self, sessions):
        self.sessions = sessions
        pd.set_option('future.no_silent_downcasting', True)
        
    def clean_sessions(self):
        cleaned_sessions = []
        for session in self.sessions:
            # Sürücü sayısını kontrol et
            unique_drivers_count = session.laps["Driver"].nunique()
            if unique_drivers_count != 20:
                print(f"Skipping session {session.name} : Driver count is {unique_drivers_count}, not 20.")
                continue  # Bu session'ı işleme
            
            # Position sütununda null kontrolü (results tablosunda)
            if session.results["Position"].isnull().any():
                print(f"Skipping session {session.name} : Contains null values in 'Position' column of results.")
                continue
            # Laps içindeki Position sütununda null kontrolü
            if session.results["Position"].isnull().any():
                print(f"Skipping session {session.name} : Contains null values in 'Position' column of results.")
                continue
                
            # Orijinal session verilerini kopyalayarak temizlik yapıyoruz
            cleaned_session = self._clean_session(session)
            
            
            
            cleaned_sessions.append(cleaned_session)
        return cleaned_sessions



    def _clean_session(self, session):
        max_lap = int(max(session.laps["LapNumber"].unique()))
        
        # Gerekli sütunları tutalım ve bir kopya oluşturalım
        session.laps = session.laps[[
            "Time", "DriverNumber", "LapTime", "LapNumber", 
            "SpeedI1", "SpeedI2", "SpeedST", 
            "Sector1Time", "Sector2Time", "Sector3Time", 'Sector1SessionTime', 'Sector2SessionTime', 'Sector3SessionTime', 'SpeedFL',
            #"Compound", "FreshTyre", "Team"
            "TyreLife", "Position"
        ]].copy()
        
        # Eksik veriler için -1 yerine 0 koyalım
        session.laps.loc[:, "DidLeaveRace"] = 0  
        
        # Driver'lara göre grupla
        grouped = session.laps.groupby('DriverNumber', sort=False)
        
        # Grupları bir listeye ekleyelim
        driver_list = [group for _, group in grouped]

        # Verilerde eksik olan lap'ları tamamla
        self._add_missing_laps(driver_list, max_lap)
        
        # Her sürücü için veriyi temizle
        self._clean_driver_data(driver_list, session, max_lap)
        
        # Tüm veriyi birleştir
        session.laps = pd.concat(driver_list, ignore_index=True)
        
        return session
    
    def _add_missing_laps(self, driver_list, max_lap):
        for index, df in enumerate(driver_list):
            current_row_count = len(df)
            df = df.reset_index(drop=True)  # İndeksi sıfırla
            
            if current_row_count < max_lap:
                rows_to_add = max_lap - current_row_count
                missing_rows = pd.DataFrame([[-1] * len(df.columns)] * rows_to_add, columns=df.columns)
                df = pd.concat([df, missing_rows], axis=0).reset_index(drop=True)
            driver_list[index] = df
    
    def _clean_driver_data(self, driver_list, session, max_lap):
        for index, df in enumerate(driver_list):
            df = df.reset_index(drop=True)
            
            # Time ve LapTime için -1 yerine 0 koy
            df["Time"] = df["Time"].apply(lambda x: 0 if x == -1 else x.total_seconds())
            df["LapTime"] = df["LapTime"].apply(lambda x: 0 if x == -1 else x.total_seconds())
                        # İşlem yapılacak sütunların isimleri
            columns = ["Sector1Time", "Sector2Time", "Sector3Time", "Sector1SessionTime", "Sector2SessionTime", "Sector3SessionTime"]
            
            # Her sütun için işlemi uygulama
            for col in columns:
                df[col] = df[col].apply(lambda x: 0 if x == -1 else x.total_seconds())

            
            # Driver, DriverNumber sütunlarını düzelt
            df['DriverNumber'] = df['DriverNumber'].replace(-1, pd.NA).ffill()
            
            # LapNumber sütununu sıfırla
            df["LapNumber"] = range(1, len(df) + 1)
            
            # TyreLife için -1 değerlerini doldur
            for i in range(1, len(df)):
                if df.loc[i, 'TyreLife'] == -1:
                    df.loc[i, 'TyreLife'] = df.loc[i - 1, 'TyreLife'] + 1
    
            # Eğer ilk turda TyreLife NaN ise 0 yap
            if pd.isna(df.loc[0, 'TyreLife']):
                df.loc[0, 'TyreLife'] = 0
                
            # TyreLife için -1 veya NaN değerlerini doldur
            for i in range(1, len(df)):
                if pd.isna(df.loc[i, 'TyreLife']) or df.loc[i, 'TyreLife'] == -1:
                    df.loc[i, 'TyreLife'] = df.loc[i - 1, 'TyreLife'] + 1
    
            # Compound, FreshTyre, Team sütunları için -1 değerlerini doldur
            # df['Compound'] = df['Compound'].replace(-1, pd.NA).ffill()
            # df['FreshTyre'] = df['FreshTyre'].replace(-1, pd.NA).ffill()
            # df['Team'] = df['Team'].replace(-1, pd.NA).ffill()
            
            # Position için -1 değerlerini düzgün şekilde doldur
            for i in range(1, len(df)):
                if df.loc[i, 'Position'] == -1:
                    position_value = session.results[session.results['DriverNumber'] == df.loc[i, 'DriverNumber']]['Position'].values
                    if len(position_value) > 0:
                        df.loc[i, 'Position'] = position_value[0]
                    else:
                        print(session.name)
            
            # DidLeaveRace durumunu güncelle
            for i in range(1, len(df)):
                if df.loc[i, 'DidLeaveRace'] == -1:
                    status_value = session.results[session.results['DriverNumber'] == df.loc[i, 'DriverNumber']]['Status'].values
                    if len(status_value) > 0:
                        status = status_value[0]
                        if status == "Finished" or (status.startswith("+") and status.endswith("Laps")):
                            df.loc[i, 'DidLeaveRace'] = 0
                        else:
                            df.loc[i, 'DidLeaveRace'] = 1
            
            # Tüm kolonlarda ffill ve bfill işlemi yap
            df = df.ffill().bfill()
            
            driver_list[index] = df



