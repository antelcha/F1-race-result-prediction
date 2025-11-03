from abc import ABC, abstractmethod
import numpy as np
from typing import List, Dict, Any, Tuple, NamedTuple
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from bokeh.plotting import figure, show
from bokeh.layouts import row, column
from bokeh.palettes import RdYlBu11 as palette

class ModelConfig(NamedTuple):
    """Model konfigürasyonu için veri sınıfı"""
    name: str
    model: Any

class ComparisonPresenter(ABC):
    """Model karşılaştırma sonuçlarını sunan abstract base class"""
    
    @abstractmethod
    def present_comparison(self, model_results: List[Dict[str, Any]], test_data: Any = None) -> None:
        """
        Karşılaştırma sonuçlarını sunar
        
        Args:
            model_results: Her model için sonuçları içeren dictionary listesi
            test_data: Test verisi
        """
        pass

class DetailedComparisonPresenter(ComparisonPresenter):
    """Detaylı karşılaştırma sonuçlarını sunan presenter"""
    
    def present_comparison(self, model_results: List[Dict[str, Any]], test_data: Any = None) -> None:
        print("\nModel Karşılaştırması")
        print("=" * 50)
        
        # Model performanslarını sırala (MAE'ye göre)
        sorted_results = sorted(model_results, key=lambda x: x['model_mae'])
        
        # En iyi model
        best_model = sorted_results[0]
        print(f"\nEn İyi Model: {best_model['name']}")
        print(f"MAE: {best_model['model_mae']:.2f}")
        print(f"Random Baseline'dan İyileştirme: {best_model['improvement']:.1f}%")
        print(f"Format: {'One-Hot' if best_model['is_onehot'] else 'Normal'}")
        
        # Yarış bilgisini göster
        if test_data is not None and hasattr(test_data, 'original_session'):
            print(f"\nYarış: {str(test_data.original_session.name)}")
        
        # Tüm modellerin karşılaştırmalı sonuçları
        model_summary = pd.DataFrame([{
            'Model': result['name'],
            'Format': 'One-Hot' if result['is_onehot'] else 'Normal',
            'MAE': result['model_mae'],
            'Random MAE': result['random_stats']['avg'],
            'İyileştirme (%)': result['improvement']
        } for result in sorted_results])
        
        print("\nTüm Modeller:")
        print(model_summary.to_string(index=False, float_format=lambda x: '{:.2f}'.format(x)))
        
        # Detaylı pozisyon analizi
        print("\nPozisyon Bazlı Karşılaştırma:")
        
        # Sürücü bazlı sonuçlar
        n_drivers = len(sorted_results[0]['pred_positions'])
        
        # Sürücü kısaltmalarını al
        try:
            # Results'ı DataFrame'e çevir ve DriverNumber'a göre sırala
            results_df = pd.DataFrame(test_data.original_session.results)
            results_df['DriverNumber'] = results_df['DriverNumber'].astype(int)
            results_df = results_df.sort_values('DriverNumber')
            driver_abbrevs = results_df['Abbreviation'].iloc[:n_drivers].tolist()
        except (AttributeError, KeyError, TypeError):
            driver_abbrevs = ['---'] * n_drivers
        
        # Eğer kısaltma listesi yetersizse, eksik kısımları '---' ile doldur
        if len(driver_abbrevs) < n_drivers:
            driver_abbrevs.extend(['---'] * (n_drivers - len(driver_abbrevs)))
        
        # DataFrame için veri hazırla
        comparison_data = []
        for driver in range(n_drivers):
            row_data = {
                'No': driver + 1,
                'Kısaltma': driver_abbrevs[driver],
                'Gerçek': int(sorted_results[0]['true_positions'][driver])
            }
            
            # Her model için tahmin ve hata ekle
            for result in sorted_results:
                model_name = result['name']
                try:
                    pred = int(result['pred_positions'][driver])
                    error = pred - int(sorted_results[0]['true_positions'][driver])
                    row_data[f'{model_name} (Tahmin)'] = pred
                    row_data[f'{model_name} (Hata)'] = error
                except (ValueError, TypeError, IndexError):
                    row_data[f'{model_name} (Tahmin)'] = '---'
                    row_data[f'{model_name} (Hata)'] = '---'
            
            comparison_data.append(row_data)
        
        # DataFrame oluştur ve göster
        comparison_df = pd.DataFrame(comparison_data)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        print("\n" + comparison_df.to_string(index=False))
        
        # MAE özeti
        print("\nOrtalama Mutlak Hatalar (MAE):")
        mae_summary = pd.DataFrame([{
            'Model': result['name'],
            'MAE': result['model_mae']
        } for result in sorted_results])
        print(mae_summary.to_string(index=False, float_format=lambda x: '{:.2f}'.format(x)))

class SimpleComparisonPresenter(ComparisonPresenter):
    """Basit karşılaştırma sonuçlarını sunan presenter"""
    
    def present_comparison(self, model_results: List[Dict[str, Any]], test_data: Any = None) -> None:
        sorted_results = sorted(model_results, key=lambda x: x['model_mae'])
        
        print("\nModel Karşılaştırması (MAE)")
        print("-" * 40)
        for result in sorted_results:
            format_str = 'One-Hot' if result['is_onehot'] else 'Normal'
            print(f"{result['name']} ({format_str}): {result['model_mae']:.2f}")

class PlotlyComparisonPresenter(ComparisonPresenter):
    def present_comparison(self, model_results: List[Dict[str, Any]], test_data: Any = None) -> None:
        sorted_results = sorted(model_results, key=lambda x: x['model_mae'])
        
        # MAE Karşılaştırma Grafiği
        fig1 = px.bar(
            x=[result['name'] for result in sorted_results],
            y=[result['model_mae'] for result in sorted_results],
            title="Model MAE Karşılaştırması",
            labels={'x': 'Model', 'y': 'MAE'},
            color=[result['model_mae'] for result in sorted_results],
            color_continuous_scale='RdYlGn_r'
        )
        
        # Pozisyon Bazlı Hata Grafiği
        fig2 = make_subplots(rows=1, cols=len(sorted_results),
                           subplot_titles=[result['name'] for result in sorted_results])
        
        for idx, result in enumerate(sorted_results, 1):
            true_pos = result['true_positions']
            pred_pos = result['pred_positions']
            errors = pred_pos - true_pos
            
            scatter = go.Scatter(
                x=list(range(1, len(true_pos) + 1)),
                y=errors,
                mode='markers+lines',
                name=result['name'],
                marker=dict(
                    size=10,
                    color=errors,
                    colorscale='RdYlGn_r',
                    showscale=True
                )
            )
            fig2.add_trace(scatter, row=1, col=idx)
            
        fig2.update_layout(title="Pozisyon Bazlı Hatalar",
                          showlegend=True,
                          height=600)
        
        fig1.show()
        fig2.show()

class SeabornComparisonPresenter(ComparisonPresenter):
    def present_comparison(self, model_results: List[Dict[str, Any]], test_data: Any = None) -> None:
        sorted_results = sorted(model_results, key=lambda x: x['model_mae'])
        
        # Heatmap için veri hazırlama
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # MAE Karşılaştırması
        sns.barplot(
            x=[result['name'] for result in sorted_results],
            y=[result['model_mae'] for result in sorted_results],
            ax=ax1,
            palette='viridis'
        )
        ax1.set_title('Model MAE Karşılaştırması')
        ax1.set_ylabel('MAE')
        
        # Pozisyon Hatası Dağılımı
        error_data = []
        for result in sorted_results:
            errors = result['pred_positions'] - result['true_positions']
            for i, error in enumerate(errors):
                error_data.append({
                    'Model': result['name'],
                    'Sürücü': i + 1,
                    'Hata': error
                })
        
        sns.heatmap(
            pd.pivot_table(
                pd.DataFrame(error_data),
                values='Hata',
                index='Sürücü',
                columns='Model'
            ),
            cmap='RdYlGn_r',
            center=0,
            ax=ax2
        )
        ax2.set_title('Pozisyon Bazlı Hata Dağılımı')
        
        plt.tight_layout()
        plt.show()

class BokehComparisonPresenter(ComparisonPresenter):
    def present_comparison(self, model_results: List[Dict[str, Any]], test_data: Any = None) -> None:
        sorted_results = sorted(model_results, key=lambda x: x['model_mae'])
        
        # MAE Karşılaştırma grafiği
        p1 = figure(title="Model MAE Karşılaştırması", 
                   x_range=[result['name'] for result in sorted_results],
                   height=400)
        
        p1.vbar(x=[result['name'] for result in sorted_results],
                top=[result['model_mae'] for result in sorted_results],
                width=0.5,
                color=palette[3])
        
        # Pozisyon bazlı hata grafiği
        p2 = figure(title="Pozisyon Bazlı Hatalar", height=400)
        
        for idx, result in enumerate(sorted_results):
            errors = result['pred_positions'] - result['true_positions']
            p2.line(range(1, len(errors) + 1), errors,
                   line_color=palette[idx],
                   legend_label=result['name'],
                   line_width=2)
            p2.circle(range(1, len(errors) + 1), errors,
                     color=palette[idx],
                     size=8)
        
        show(column(p1, p2))

class ModelComparator:
    """Birden fazla modeli karşılaştıran sınıf"""
    
    def __init__(self, presenter: ComparisonPresenter):
        self.presenter = presenter
    
    def compare_models(self, models: List[ModelConfig], test_data: Any, 
                      num_random_trials: int = 100) -> None:
        """
        Verilen modelleri karşılaştırır ve sonuçları sunar
        
        Args:
            models: ModelConfig nesnelerinden oluşan liste
            test_data: Test verisi
            num_random_trials: Random baseline için yapılacak deneme sayısı
        """
        model_results = []
        
        # Test verisini hazırla
        x_test = test_data.x.reshape(-1, 40, 20, 12)
        if len(x_test.shape) == 3:  # Eğer tek örnek ise
            x_test = np.expand_dims(x_test, axis=0)
        
        # Gerçek değerleri bir kez al ve sakla
        true_positions = self._get_true_positions(test_data.y, test_data.y.shape[-1] == 20)
        if len(true_positions.shape) == 0:  # Eğer tek değer ise
            true_positions = np.array([true_positions])
        
        # Her sürücü için bir pozisyon olduğundan emin ol
        if len(true_positions) < 20:
            true_positions = np.repeat(true_positions, 20//len(true_positions) + 1)[:20]
        
        for model_config in models:
            try:
                # Model tahminleri
                predictions = model_config.model.predict(x_test)
                
                # One-hot encoding kontrolü - daha detaylı kontrol
                if len(predictions.shape) > 1 and predictions.shape[-1] == 20:
                    # Tahminlerin 0-1 arasında olup olmadığını kontrol et
                    is_onehot = np.all((predictions >= 0) & (predictions <= 1))
                else:
                    is_onehot = False
                
                # Tahminleri pozisyonlara çevir
                pred_positions = self._convert_to_positions(predictions, is_onehot)
                
                # Her sürücü için bir pozisyon olduğundan emin ol
                if len(pred_positions) < 20:
                    pred_positions = np.repeat(pred_positions, 20//len(pred_positions) + 1)[:20]
                
                # Model MAE hesapla
                model_mae = np.mean(np.abs(pred_positions - true_positions))
                
                # Random baseline hesapla
                random_stats = self._calculate_random_baseline(true_positions, num_random_trials)
                
                # İyileştirme oranı
                improvement = ((random_stats['avg'] - model_mae) / random_stats['avg']) * 100
                
                # Sonuçları sakla
                model_results.append({
                    'name': model_config.name,
                    'model_mae': model_mae,
                    'pred_positions': pred_positions,
                    'true_positions': true_positions,
                    'random_stats': random_stats,
                    'improvement': improvement,
                    'is_onehot': is_onehot
                })
            except Exception as e:
                print(f"\nHata ({model_config.name}): {str(e)}")
                print("Model değerlendirmeye alınmayacak.")
                continue
        
        if not model_results:
            print("\nHiçbir model başarıyla değerlendirilemedi.")
            return
        
        # Sonuçları presenter ile sun
        self.presenter.present_comparison(model_results, test_data)
    
    def _get_true_positions(self, y: np.ndarray, is_onehot_input: bool) -> np.ndarray:
        """Gerçek pozisyonları formatına göre alır"""
        if is_onehot_input:
            positions = np.argmax(y, axis=1) + 1
        else:
            # String değerleri sayıya çevir
            try:
                positions = np.array([float(pos) for pos in y.reshape(-1)[:20]], dtype=int)
            except (ValueError, TypeError):
                # Eğer çevrilemezse orijinal değerleri kullan
                positions = y.reshape(-1)[:20]
        
        # Tek değer için düzeltme
        if len(positions.shape) == 0:
            positions = np.array([positions])
            
        return positions
    
    def _calculate_random_baseline(self, true_positions: np.ndarray, 
                                 num_trials: int) -> Dict[str, float]:
        """Random baseline istatistiklerini hesaplar"""
        n_drivers = 20
        random_mae_scores = []
        
        for _ in range(num_trials):
            random_positions = np.random.permutation(n_drivers) + 1
            random_mae = np.mean(np.abs(random_positions - true_positions))
            random_mae_scores.append(random_mae)
        
        return {
            'avg': np.mean(random_mae_scores),
            'std': np.std(random_mae_scores),
            'min': min(random_mae_scores),
            'max': max(random_mae_scores)
        }
    
    def _convert_to_positions(self, predictions: np.ndarray, is_onehot: bool) -> np.ndarray:
        """Tahminleri pozisyonlara çevirir"""
        if is_onehot:
            predictions = predictions.reshape(-1, 20)
            n_drivers = predictions.shape[0]
            positions = np.zeros(n_drivers, dtype=int)
            used_positions = set()
            
            driver_probs = []
            for i in range(n_drivers):
                probs = [(float(prob), pos+1) for pos, prob in enumerate(predictions[i])]
                probs.sort(key=lambda x: x[0], reverse=True)
                driver_probs.append(probs)
            
            for i in range(n_drivers):
                probs = driver_probs[i]
                for prob, pos in probs:
                    if pos not in used_positions:
                        positions[i] = pos
                        used_positions.add(pos)
                        break
                
                # Eğer hiç pozisyon atanmadıysa, kalan pozisyonlardan birini ata
                if positions[i] == 0:
                    remaining_positions = set(range(1, 21)) - used_positions
                    if remaining_positions:
                        pos = min(remaining_positions)
                        positions[i] = pos
                        used_positions.add(pos)
            
            return positions
        else:
            # Normal tahminler için
            predictions = predictions.reshape(-1)
            if len(predictions) == 1:  # Tek tahmin durumu
                return np.array([int(predictions[0])])
            
            # Çoklu tahmin durumu
            pred_flat = predictions[:20]  # İlk 20 tahmini al
            positions = np.zeros_like(pred_flat, dtype=int)
            
            # Her değer için, kendisinden küçük kaç değer olduğunu say
            for i, value in enumerate(pred_flat):
                smaller_count = np.sum(pred_flat < value)
                positions[i] = smaller_count + 1
            
            return positions

# Kullanım örneği:
"""
# Modelleri hazırla
models = [
    ModelConfig("One-Hot Model", model_builder.model),
    ModelConfig("Normal Model", model_builder1.model)
]

# Detaylı karşılaştırma için
detailed_presenter = DetailedComparisonPresenter()
comparator = ModelComparator(detailed_presenter)
comparator.compare_models(models, test[0])
""" 