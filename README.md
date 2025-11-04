Our graduation project focused on developing an AI model to predict Formula 1 race outcomes by analyzing
historical race data obtained from the Ergast Developer API and FastF1. The study examined key performance
factors such as driver results and track conditions. Both machine learning models (CatBoost, XGBoost,
LightGBM, HistGradientBoostingRegressor) and deep learning architectures (CNN+LSTM, LSTM with
TimeDistributed) were evaluated.
TimeDistributed LSTM achieving the best performance by effectively capturing sequential dependencies in lap
data. Using this approach, the model predicted final driver positions based on the first 10, 20, 30, or 40 laps of a
race, reaching a Mean Absolute Error (MAE) as low as 1.90 on the test dataset.
